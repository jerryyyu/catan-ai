"""Networks that read public game history (``history_rows``) beside the frozen served value net.

The reader (test A) turns one decision's hand-made summary (``history_rows.summarize``) into an offset for the net's four
player tokens and its global token [n, 24, width]. Its last layers start at zero, so an untrained history changes
nothing.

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


def make_reader(torch, width=128, d=64):
    from torch import nn

    def head(inputs):
        out = nn.Sequential(nn.Linear(inputs, d), nn.GELU(), nn.Linear(d, width))
        nn.init.zeros_(out[2].weight)
        nn.init.zeros_(out[2].bias)
        return out

    class Summary(nn.Module):
        def __init__(self):
            super().__init__()
            self.player, self.whole = head(hr.N_SUMMARY), head(4 * hr.N_SUMMARY)

        def forward(self, players):
            """[n, 4, N_SUMMARY] -> [n, 24, width]: nothing on the tiles, then the players and the global token."""
            players = torch.log1p(players)
            tiles = players.new_zeros(len(players), FIRST, width)
            return torch.cat([tiles, self.player(players), self.whole(players.flatten(1))[:, None]], 1)

    return Summary()


def make_value(torch, served):
    from torch import nn

    class HistoryValue(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = jp.make_net(torch, served).requires_grad_(False)
            self.history = make_reader(torch)

        def train(self, mode=True):
            super().train(mode)
            self.trunk.eval()
            return self

        def forward(self, x, history):
            """Logits of P(win) for end-of-turn rows ``x`` [n, V3_WIDTH + EXTRA]."""
            return self.trunk.value(self.trunk.encoder(self.trunk.embed(x) + self.history(history)))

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


def make_policy(torch, served, layers=2, width=128):
    from torch import nn
    base = jp.make_head(torch, served, layers, width)

    class HistoryPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.history = make_reader(torch, width)

        def forward(self, x, history):
            """(action logits, the served value's logit): the value is untouched by history here."""
            return self.base(x, self.history(history))

    return HistoryPolicy()
