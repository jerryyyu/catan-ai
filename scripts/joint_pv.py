"""Joint policy + value network on one encoder-v3 trunk: action space, inputs, torch model and serving object.

The trunk is the served value net's tiles transformer (``tiles_value_v3``: 19 tile, 4 player and 1 global tokens), so
the value half of a trained checkpoint exports to the planner's native value kernel unchanged. The policy half scores
every legal action of a decision from the same tokens:

* board actions are read off the tile tokens (per tile: its robber hex, 6 corner settlements, 6 corner cities and 6
  side roads); a vertex or edge action sums the logits of the tiles it touches;
* a steal is read off the victim's player token;
* everything else (roll, end turn, purchases, cards, bank trades, discards, answers, trade offers) off the global one.

Inputs are the v3 row of ``encoding_v3.encode_v3`` on the seat's card-counted world plus ``EXTRA`` columns of our own
decision state (offers already made this turn, cards still to discard, setup index). Nothing else is read, so hidden
cards cannot reach the policy (``tests/test_joint_pv.py`` scrambles them).

A trade offer has no recipient: OpenHex shows every offer to every seat. The offer shapes are the planner's (1:1, 2:1
and 1+1:1), and an offer made this turn is not offered again.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

RES = ('brick', 'lumber', 'wool', 'grain', 'ore')
V3_WIDTH = 1797
MAX_OFFERS = 6                       # offers per turn before the policy must do something else


def _offers():
    out = []
    for n in (1, 2):
        out += [(((g, n),), r) for g in RES for r in RES if r != g]
    for i, a in enumerate(RES):
        out += [(((a, 1), (b, 1)), r) for b in RES[i + 1:] for r in RES if r not in (a, b)]
    return tuple(out)


OFFERS = _offers()                   # 70 (give, receive) pairs
OFFER_ID = {o: i for i, o in enumerate(OFFERS)}
EXTRA = len(OFFERS) + 3              # offered this turn, offers made / 6, own discards owed / 8, setup index / 8
ROLL, END, BUY, KNIGHT, ROADS2 = range(5)
MONO, YOP, BANK, DISCARD, ACCEPT, REJECT, OFFER = 5, 10, 25, 45, 50, 51, 52
N_GLOBAL = OFFER + len(OFFERS)       # 122
STEAL = N_GLOBAL
ROBBER = STEAL + 3
SETTLE = ROBBER + 19
CITY = SETTLE + 54
ROAD = CITY + 54
N_ACTIONS = ROAD + 72                # 324
_YOP = {(i, j): k for k, (i, j) in enumerate((i, j) for i in range(5) for j in range(i, 5))}
_R = {r: i for i, r in enumerate(RES)}
PHASES = ('setup_settlement', 'setup_road', 'roll', 'actions', 'discard', 'robber', 'steal', 'trade_response',
          'free_roads')


def _name(r):
    return getattr(r, 'value', r)


@lru_cache(maxsize=1)
def _geometry():
    from catan_ai.engine import Game
    from catan_ai.tiles_value import tile_geometry
    board = Game.new(list('abcd'), 0).board
    edges = {tuple(sorted(e)): i for i, e in enumerate(board.edges)}
    return edges, tile_geometry(board)


def offer_key(give, receive):
    """The ``OFFERS`` index of an engine offer's bundles, or None for a shape outside the action space."""
    g = tuple(sorted(((_name(r), int(n)) for r, n in give.items() if n), key=lambda t: _R[t[0]]))
    w = [(_name(r), int(n)) for r, n in receive.items() if n]
    return OFFER_ID.get((g, w[0][0])) if len(w) == 1 and w[0][1] == 1 else None


def action_index(action, seat) -> int | None:
    """Index of an engine action in the fixed action space (None: not representable)."""
    t = action['type']
    if t == 'build_road':
        return ROAD + _geometry()[0][tuple(sorted(action['edge']))]
    if t == 'build_settlement':
        return SETTLE + action['vertex']
    if t == 'build_city':
        return CITY + action['vertex']
    if t == 'bank_trade':
        g, r = _R[_name(action['give'])], _R[_name(action['receive'])]
        return BANK + 4 * g + (r if r < g else r - 1)
    if t == 'offer_trade':
        k = offer_key(action['give'], action['receive'])
        return None if k is None else OFFER + k
    if t == 'discard':
        return DISCARD + _R[_name(action['resource'])]
    if t == 'move_robber':
        return ROBBER + action['tile']
    if t == 'steal':
        return STEAL + ((action['victim'] - seat) & 3) - 1
    if t == 'play_development':
        card = action['card']
        if card == 'monopoly':
            return MONO + _R[_name(action['resource'])]
        if card == 'year_of_plenty':
            pair = action['resources']
            return YOP + _YOP[tuple(sorted(_R[_name(r)] for r in pair))] if len(pair) == 2 else None
        return KNIGHT if card == 'knight' else ROADS2
    return {'roll': ROLL, 'end_turn': END, 'buy_development': BUY, 'accept_trade': ACCEPT, 'reject_trade': REJECT}[t]


def legal_offers(view, seat, made=()):
    """{index: offer bundles} the seat can make now: cards held, not offered this turn, under ``MAX_OFFERS``."""
    if view.phase != 'actions' or len(made) >= MAX_OFFERS:
        return {}
    hand = {_name(r): n for r, n in view.players[seat].resources.items()}
    if not any(p.resource_count for s, p in enumerate(view.players) if s != seat):
        return {}
    return {OFFER + k: (dict(give), {want: 1}) for k, (give, want) in enumerate(OFFERS)
            if k not in made and all(hand[r] >= n for r, n in give)}


def options(view, seat, made=(), offers=True):
    """{action index: engine action} for every legal choice of this decision; an offer names the seat with the
    fewest public points as the preferred partner."""
    out = {}
    for a in view.actions:
        i = action_index(a, seat)
        if i is not None:
            out.setdefault(i, a)
    if offers:
        low = min((s for s in range(4) if s != seat and view.players[s].resource_count),
                  key=lambda s: (view.players[s].public_points, (s - seat) & 3), default=None)
        for i, (give, want) in legal_offers(view, seat, made).items():
            out[i] = {'type': 'offer_trade', 'recipient': low, 'give': give, 'receive': want}
    return out


def extra_row(view, seat, made=()):
    x = [0.0] * EXTRA
    for k in made:
        x[k] = 1.0
    n = len(OFFERS)
    x[n] = len(made) / MAX_OFFERS
    x[n + 1] = view.discard_remaining.get(seat, 0) / 8
    x[n + 2] = view.setup_index / 8 if view.phase.startswith('setup') else 0.0
    return x


def input_row(view, world, made=()):
    """[1797 + EXTRA] input of one decision. ``world``: the planner's card-counted projection of ``view``."""
    import numpy as np
    from encoding_v3 import context, extend
    from catan_ai.encoding import encode
    v3 = extend([encode(view, world)], context(view))[0]
    return np.concatenate([v3, extra_row(view, view.seat, made)]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ torch model
def make_net(torch, stem=None, d=128, layers=4):
    """The joint net; ``stem`` (an encoder-v3 value export) initializes trunk and value head."""
    import numpy as np
    from torch import nn
    from encoding_v3 import token_index
    tiles, players, glob = (torch.tensor(t) for t in token_index())
    _, geometry = _geometry()
    corner = torch.tensor([c for c, _ in geometry]).reshape(-1)
    side = torch.tensor([s for _, s in geometry]).reshape(-1)

    class JointPV(nn.Module):
        def __init__(self):
            super().__init__()
            for name, t in (('tidx', tiles), ('pidx', players), ('gidx', glob), ('corner', corner), ('side', side),
                            ('types', torch.tensor([0] * 19 + [1] * 4 + [2])),
                            ('mean', torch.zeros(V3_WIDTH)), ('sd', torch.ones(V3_WIDTH))):
                self.register_buffer(name, t)
            self.tile, self.player, self.glob = nn.Linear(158, d), nn.Linear(36, d), nn.Linear(61, d)
            self.extra = nn.Linear(EXTRA, d, bias=False)
            self.pos, self.kind = nn.Parameter(torch.zeros(24, d)), nn.Parameter(torch.zeros(3, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 1)
            self.p_norm = nn.LayerNorm(d)
            self.p_tile = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 19))
            self.p_player = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
            self.p_glob = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, N_GLOBAL))
            nn.init.zeros_(self.extra.weight)

        def tokens(self, x):
            return self.encoder(self.embed(x))

        def embed(self, x):
            v = (x[:, :V3_WIDTH] - self.mean) / self.sd
            g = self.glob(v[:, self.gidx]) + self.extra(x[:, V3_WIDTH:])
            h = torch.cat([self.tile(v[:, self.tidx]), self.player(v[:, self.pidx]), g[:, None]], 1)
            return h + self.pos + self.kind[self.types]

        def value(self, h):
            return self.head(self.norm(h[:, -1]))[:, 0]

        def policy(self, h):
            heads = {k: getattr(self, k) for k in ('p_norm', 'p_tile', 'p_player', 'p_glob')}
            return action_logits(torch, heads, h, self.corner, self.side)

        def forward(self, x):
            h = self.tokens(x)
            return self.policy(h), self.value(h)

    net = JointPV()
    if stem is not None:
        with np.load(f'{stem}.npz') as z:
            w = {k[2:]: torch.from_numpy(z[k].copy()) for k in z.files if k.startswith('w:')}
            mean, sd = torch.from_numpy(z['mean'].copy()).float(), torch.from_numpy(z['sd'].copy()).float()
        missing, unexpected = net.load_state_dict(w, strict=False)
        if unexpected or any(not k.startswith(('p_', 'extra', 'tidx', 'pidx', 'gidx', 'corner', 'side', 'types',
                                               'mean', 'sd')) for k in missing):
            raise ValueError(f'value export does not match the joint trunk: {missing} {unexpected}')
        # Columns constant in end_turn rows (phase, offer, free roads) carry untrained weights and a 1e-6 sd. Zero
        # both effects: the value of every end_turn row is unchanged and other phases start from a finite input.
        dead = sd < 1e-3
        with torch.no_grad():
            net.mean.copy_(mean)
            net.sd.copy_(torch.where(dead, torch.ones_like(sd), sd))
            for layer, index in ((net.tile, tiles.T), (net.player, players.T), (net.glob, glob[:, None])):
                layer.weight[:, dead[index].all(1)] = 0
    return net


def make_head(torch, served, layers=0, width=128, d=128):
    """A policy head on the frozen served value net ``served`` (a value export): H1 with ``layers`` 0, H2 with 1 or 2.

    The trunk and value head never train, so the value is the served net's bit for bit. The head reads the trunk's
    final tokens beside its input tokens (the last layer trained the global token only, so a tile's own corners are
    clearest before it) and the raw global columns with ``EXTRA``: the served net only ever saw end_turn rows and
    carries no weight for the phase, a pending offer or free roads. ``layers`` new transformer layers of ``width`` may mix
    the tokens again; then the joint net's action heads, at that width, score every legal action."""
    from torch import nn
    trunk = make_net(torch, served)
    action = make_net(torch, d=width)

    class FrozenPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = trunk.requires_grad_(False)
            self.mix = nn.Linear(2 * d, width)
            self.decision = nn.Sequential(nn.Linear(61 + EXTRA, width), nn.GELU(), nn.Linear(width, width))
            layer = nn.TransformerEncoderLayer(width, 4 if width == 128 else 8, 2 * width, dropout=0.0,
                                               batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False) if layers else None
            self.heads = nn.ModuleDict({k: getattr(action, k) for k in ('p_norm', 'p_tile', 'p_player', 'p_glob')})
            self.register_buffer('corner', trunk.corner.clone())
            self.register_buffer('side', trunk.side.clone())

        def train(self, mode=True):
            super().train(mode)
            self.trunk.eval()
            return self

        def forward(self, x, shift=None):
            """(action logits, served value logit); ``shift`` [n, 24, width] is added to the tokens of the new layers."""
            t = self.trunk
            with torch.no_grad():
                h0 = t.embed(x)
                h = t.encoder(h0)
                value = t.value(h)
                v = (x[:, :V3_WIDTH] - t.mean) / t.sd
            g = torch.cat([v[:, t.gidx], x[:, V3_WIDTH:]], 1)
            h = self.mix(torch.cat([h, h0], -1)) + self.decision(g)[:, None]
            if shift is not None:
                h = h + shift
            if self.blocks is not None:
                h = self.blocks(h)
            return action_logits(torch, self.heads, h, self.corner, self.side), value

    return FrozenPolicy()


def action_logits(torch, heads, h, corner, side):
    """[n, N_ACTIONS] logits of the action heads ``heads`` (p_norm, p_tile, p_player, p_glob) on tokens ``h``."""
    h = heads['p_norm'](h)
    g, n = h[:, 23], len(h)
    t = heads['p_tile'](torch.cat([h[:, :19], g[:, None].expand(-1, 19, -1)], -1))
    v = heads['p_player'](torch.cat([h[:, 20:23], g[:, None].expand(-1, 3, -1)], -1))[..., 0]

    def gather(part, index, size):
        return torch.zeros(n, size, device=h.device, dtype=t.dtype).index_add_(1, index, part.reshape(n, -1))
    return torch.cat([heads['p_glob'](g), v, t[..., 0], gather(t[..., 1:7], corner, 54),
                      gather(t[..., 7:13], corner, 54), gather(t[..., 13:19], side, 72)], 1)


def value_arrays(net):
    """(weights, mean, sd) of the value half for ``tiles_value_v3.TilesValueNetV3.from_arrays``."""
    skip = ('p_', 'extra', 'tidx', 'pidx', 'gidx', 'corner', 'side', 'types', 'mean', 'sd')
    w = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items() if not k.startswith(skip)}
    return w, net.mean.cpu().numpy(), net.sd.cpu().numpy()


KIND = 'joint-pv-v1'
# Architectures whose trunk is the frozen served value net: (new transformer layers, width). H2 is loop v2's; the rest are
# the size comparison (scripts/joint_pv_size.py).
HEAD_SHAPES = {'H1': (0, 128), 'H2': (2, 128), 'D6': (6, 128), 'W256': (4, 256), 'L320': (5, 320)}


@lru_cache(maxsize=4)
def _read(stem):
    """(npz sha256, state, metadata) of an exported artifact, refused unless its metadata names exactly these bytes."""
    import hashlib
    import io
    import json

    import numpy as np
    path = Path(stem) if Path(stem).is_absolute() else HERE.parent / stem
    raw = Path(f'{path}.npz').read_bytes()
    meta = json.loads(Path(f'{path}.meta.json').read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if meta.get('kind') != KIND or meta.get('npz_sha256') != digest or meta.get('actions') != N_ACTIONS:
        raise ValueError(f'{stem}: not a joint policy + value artifact, or its weights differ from its metadata')
    with np.load(io.BytesIO(raw)) as z:
        return digest, {k: z[k] for k in z.files}, meta


def served_stem(stem):
    """The value export a policy artifact was trained beside (None: a joint net that carries its own value)."""
    return _read(str(stem))[2].get('served')


def artifact_sha256(stem):
    return _read(str(stem))[0]


@lru_cache(maxsize=4)
def load(stem):
    """The artifact's net on the CPU, ready for single-decision serving. A head artifact carries its frozen trunk."""
    import torch
    shape = HEAD_SHAPES.get(_read(str(stem))[2].get('arch'))
    net = make_net(torch) if shape is None else make_head(torch, None, *shape)
    net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in _read(str(stem))[1].items()})
    return net.eval()


def logits(net, rows):
    import numpy as np
    import torch
    with torch.inference_mode():
        p, v = net(torch.from_numpy(np.asarray(rows, np.float32)))
    return p.double().numpy(), v.double().numpy()


def log_sum_exp(values):
    peak = max(values)
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def log_softmax(values):
    norm = log_sum_exp(values)
    return [v - norm for v in values]
