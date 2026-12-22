"""Networks that read public game history (``history_rows``) beside the frozen served value net.

Both readers turn one decision's history into an offset for the net's four player tokens and its global token
[n, 24, width]. Their last layer starts at zero, so an untrained history changes nothing.

* ``summary`` (test A): ``history_rows.summarize``'s hand-made numbers per player and the dice seen, one hidden layer.
* ``turns`` (test B): one token per completed turn, plus how long ago it was, two small transformer layers, and the mean
  over real turns.

* ``HistoryValue``: the served value net, frozen, with the offset added to its input tokens. A served net already adds a
  fixed offset per token (``embed``), so a seat shifts that once per decision (``shift_served``): the kernels run
  unchanged and every afterstate of a decision shares one history pass. Only the reader trains.
* ``HistoryPolicy``: the H2 policy head on the frozen trunk, with the offset added before its new layers.
"""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import history_rows as hr  # noqa: E402
import joint_pv as jp  # noqa: E402


FIRST = 19   # tokens 19-22 are the players (the seat itself first), 23 the global one
KINDS = ('summary', 'turns')


def make_reader(torch, kind, width=128, d=64, layers=2):
    from torch import nn

    def silent(layer):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer

    def place(players, whole):
        """[n, 24, width]: nothing on the tiles, then the players' offsets and the global one."""
        tiles = players.new_zeros(len(players), FIRST, players.shape[-1])
        return torch.cat([tiles, players, whole[:, None]], 1)

    class Summary(nn.Module):
        def __init__(self):
            super().__init__()
            self.player = nn.Sequential(nn.Linear(hr.N_SUMMARY, d), nn.GELU(), silent(nn.Linear(d, width)))
            self.whole = nn.Sequential(nn.Linear(4 * hr.N_SUMMARY + hr.N_DICE, d), nn.GELU(), silent(nn.Linear(d, width)))

        def forward(self, players, dice):
            players, dice = (torch.sign(v) * torch.log1p(v.abs()) for v in (players, dice))
            return place(self.player(players), self.whole(torch.cat([players.flatten(1), dice], 1)))

    class Turns(nn.Module):
        def __init__(self):
            super().__init__()
            self.turn = nn.Linear(hr.WIDTH, d)
            self.age = nn.Embedding(hr.MAX_TURNS, d)
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.out = silent(nn.Linear(d, 5 * width))

        def forward(self, rows, mask):
            """``rows`` [n, turns, WIDTH], newest last; ``mask`` True on real turns. Without history the offset is 0."""
            n, turns = mask.shape
            some, safe = mask.any(1), mask.clone()
            safe[:, -1] |= ~some   # a decision without history attends to its one empty token
            h = self.turn(torch.log1p(rows.float())) + self.age(torch.arange(turns - 1, -1, -1, device=mask.device))
            h = self.norm(self.blocks(h, src_key_padding_mask=~safe))
            m = safe.unsqueeze(-1).to(h.dtype)
            out = self.out((h * m).sum(1) / m.sum(1)) * some.unsqueeze(-1).to(h.dtype)
            out = out.view(n, 5, width)
            return place(out[:, :4], out[:, 4])

    return {'summary': Summary, 'turns': Turns}[kind]()


def inputs(kind, batch):
    """What a reader takes, from ``history_rows.Store.batch`` or ``pad``."""
    return hr.summarize(*batch) if kind == 'summary' else batch


def make_value(torch, served, kind):
    from torch import nn

    class HistoryValue(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = jp.make_net(torch, served).requires_grad_(False)
            self.history = make_reader(torch, kind)

        def train(self, mode=True):
            super().train(mode)
            self.trunk.eval()
            return self

        def forward(self, x, *history):
            """Logits of P(win) for end-of-turn rows ``x`` [n, V3_WIDTH + EXTRA]."""
            return self.trunk.value(self.trunk.encoder(self.trunk.embed(x) + self.history(*history)))

    return HistoryValue()


def shift_served(net, shift):
    """A served value net (``tiles_value_v3.TilesValueNetV3``, NumPy or native) under one decision's history: ``shift``
    [24, width] added to its fixed token offsets. The original is untouched; the native engine is built anew."""
    import copy
    import numpy as np
    out = copy.copy(net)
    out.embed = net.embed + np.asarray(shift, net.dtype)
    out._build_native_engine()
    return out


def make_policy(torch, served, kind, layers=2, width=128):
    from torch import nn
    base = jp.make_head(torch, served, layers, width)

    class HistoryPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.history = make_reader(torch, kind, width)

        def forward(self, x, *history):
            """(action logits, the served value's logit): the value is untouched by history here."""
            return self.base(x, self.history(*history))

    return HistoryPolicy()
