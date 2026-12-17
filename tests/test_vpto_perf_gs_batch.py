"""Run inside the pinned environment without touching a live seat."""
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'runs/external/good-settler'


@pytest.mark.skipif(not (HOME / 'weights/model.safetensors').exists(), reason='needs local GoodSettler')
def test_singleton_parity_and_independent_recurrent_streams():
    subprocess.run([HOME / '.venv/bin/python', '-I', '-c', """
import os, sys, torch
from pathlib import Path
sys.path.append('.')
from tools.openhex.goodsettler_worker import Policy
from scripts.vpto_perf_gs_batch import Batch
os.environ['GOODSETTLER_BOARD_ATTENTION'] = '1'
policy = Policy(Path('runs/external/good-settler/weights'), traced=True)
rng = torch.Generator().manual_seed(42)
for n in (2, 4, 8):
    batch = Batch(policy, n)
    pairs = [(torch.randn(1,1084,generator=rng),torch.randn(1,256,generator=rng)) for _ in range(n)]
    original = batch(pairs)
    pairs[0] = (torch.zeros_like(pairs[0][0]), policy.initial())
    changed = batch(pairs, verify=False)
    for i in range(1,n):
        for a,b in zip(original[i],changed[i],strict=True):
            assert a.numpy().tobytes()==b.numpy().tobytes()
    for invalid in (pairs[:-1],[(pairs[0][0].double(),policy.initial())]+pairs[1:],
                    [(pairs[0][0],torch.zeros(1,255))]+pairs[1:]):
        try:
            batch(invalid)
        except ValueError:
            continue
        raise AssertionError('invalid input accepted')
    batch.reference = lambda x,h: (torch.zeros(1),torch.zeros(1),h)
    try:
        batch(pairs)
    except RuntimeError as exc:
        assert 'differs' in str(exc)
    else:
        raise AssertionError('parity guard failed')
"""], cwd=ROOT, check=True)
