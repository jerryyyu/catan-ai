"""Local benchmark. Run this same file from each trusted checkout with its project Python.

    python tests/bench_goodsettler_replay.py

Uses the existing offline repeatability fixture. No requests or weights written to disk.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))


def capture():
    from tools.openhex import goodsettler
    from tools.openhex.arena import play_game

    call = goodsettler.Worker.call
    records = []

    def record(worker, req):
        result = call(worker, req)
        if req['op'] == 'decide':
            records.append(json.dumps(dict(req, op='replay', logged=result['action'])))
        return result

    with patch.object(goodsettler.Worker, 'call', record):
        row = play_game(42, 0, ['plugin:tools.openhex.goodsettler:make:uniform'] * 4)[0]
    assert row['healthy'] and not row['truncated'] and not any(row['rejected'])
    subprocess.run([goodsettler.HOME / '.venv/bin/python', '-I', Path(__file__).resolve(), '--worker',
                    goodsettler.WEIGHTS], input='\n'.join(records), text=True, check=True)


def benchmark():
    from tools.openhex import goodsettler_worker as worker

    worker.torch.set_num_threads(1)
    weights = Path('runs/external/good-settler/weights')
    requests = [json.loads(line) for line in sys.stdin]
    assert requests
    service = worker.Service(weights, sys.argv[2])
    print(service.handle({'op': 'probe'}))
    states = hashlib.sha256()
    for req in requests:
        _, _, me, _, _, g, seat = service._setup(req)
        states.update(g._state.tobytes() + g.observation(seat[me]).tobytes() + g.compute_mask().tobytes())
    print(len(requests), 'state/obs/mask', states.hexdigest())
    for _ in range(2):
        service = worker.Service(weights, sys.argv[2])
        logits = service.policy.logits
        calls = 0

        def counted(*args, logits=logits):
            nonlocal calls
            calls += 1
            return logits(*args)

        service.policy.logits = counted
        digest = hashlib.sha256()
        start = time.perf_counter()
        cpu = time.process_time()
        for req in requests:
            reply = service.replay(req)
            assert not reply['force_error']
            del reply['ms']
            digest.update(json.dumps(reply, sort_keys=True).encode())
            digest.update(service.games[req['id']]['hidden'].numpy().tobytes())
        print('wall', time.perf_counter() - start, 'cpu', time.process_time() - cpu,
              'calls', calls, 'reply/hidden', digest.hexdigest())


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        benchmark()
    else:
        capture()
