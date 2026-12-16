"""Exercise the optional offline kernel only in the pinned local environment."""
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'runs/external/good-settler'


@pytest.mark.skipif(not (HOME / 'weights/model.safetensors').exists(), reason='needs local GoodSettler')
def test_board_attention_recurrent_parity_and_guards():
    subprocess.run([HOME / '.venv/bin/python', '-I', '-c', """
import os
import sys
from pathlib import Path
sys.path.append('.')
import torch
from tools.openhex.goodsettler_worker import Policy, _BoardAttention
torch.set_num_threads(1)
weights = Path('runs/external/good-settler/weights')
os.environ['GOODSETTLER_BOARD_ATTENTION'] = '1'
try:
    Policy(weights, traced=False)
except RuntimeError as exc:
    assert 'requires traced' in str(exc)
else:
    raise AssertionError('unexpected eager fallback')

fn = torch.nn.functional.scaled_dot_product_attention
q = torch.zeros(1, 6, 78, 32)
mask = torch.full((1, 6, 78, 78), -torch.inf)
with _BoardAttention() as mode:
    for kwargs in ({'attn_mask': mask}, {'attn_mask': mask, 'dropout_p': 0.1}):
        try:
            fn(q, q, q, **kwargs)
        except RuntimeError as exc:
            assert 'unexpected GoodSettler attention' in str(exc)
        else:
            raise AssertionError('accepted incompatible attention')
    assert mode.calls == 0
assert fn is torch.nn.functional.scaled_dot_product_attention
policy = Policy(weights, traced=True)
assert policy.board_attention and policy.traced
assert 'aten::scaled_dot_product_attention' not in str(policy.forward.graph)
gen = torch.Generator().manual_seed(143)
with torch.inference_mode():
    h = ht = policy.initial()
    for _ in range(64):
        x = torch.rand(1, 1084, generator=gen)
        l, v, h = policy.net(x, h)
        lt, vt, ht = policy.forward(x, ht)
        for a, b in ((l, lt), (v, vt), (h, ht)):
            assert a.numpy().tobytes() == b.numpy().tobytes()
"""], check=True, cwd=ROOT)
