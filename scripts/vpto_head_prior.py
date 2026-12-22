"""Release 19's fast v3 seat with the learning loop's search head as its capped re-rank prior. Opt-in screen seat.

The fast seat (``vpto_perf_v3.make_fast_planner``, Release 19 on the #517 fast path) reads the u158 joint policy in
two places: the beam continuations that extend the plan menu (``LazyPicker._extend``) and the capped first-move
re-rank prior (``LazyPicker._argmax`` -> ``joint_rank.adjust``: penalty ``min(max_penalty, prior_weight x (peak -
prior))``, computed only when the pick is not ``decisive``). This seat replaces only the second. The menu, the u158
beam, the value net (any ``PINS_V3`` stem; the screen uses t16v3), the road bias, the cap, the weight, the TO offers,
the trade answers, setup and every other decision stay the fast seat's.

The head (``scripts/search_head.py``: ``Linear(d, d) -> GELU -> Linear(d, 1)`` on the pooled token of a FROZEN value
trunk) was trained on the loop cycle-1 value net c01v (``loop_c01_value.pt``), so the prior runs that trunk in torch
(CPU, float32) on the plan afterstates; the served value stays the seat's own net. Rows are built as the head was
trained on them (``search_record`` -> ``search_head.Trunk.rows`` / ``features``): the encoder-v2 afterstate rows the
value net received for each plan (``search_record.tile``, which also checks every plan's value bit for bit), cast to
float16, extended with the decision's v3 context (``encoding_v3.extend``), cast to float16 again, standardized by the
trunk's mean/sd, the pooled ``norm`` output cast to float16, then the head. Plan score = weighted mean head output
over its rows (``search_head.group_logits``); first-move score = logsumexp over its plans, log-softmax normalized over
the scored first moves (only differences enter ``adjust``). A plan with no rows (it wins at once) gives its move the
top score; moves no plan starts with get the lowest (``adjust`` never reads them).

The prior is computed exactly where the fast seat computes the u158 prior (first non-decisive ``_argmax`` of a ranked
pick, reused for the road-biased pass), so decisive picks are unchanged and pay nothing.

    plugin:scripts.vpto_head_prior:make_r16_vp_to_v3_head_seat:checkpoints/value-t16v3

Both checkpoints are local (weights are never committed) and pinned here by sha256; a missing or different file
refuses at seat construction.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:   # tiles_v3, search_head and encoding_v3 import as top-level modules
    sys.path.insert(0, str(ROOT / 'scripts'))

# Ultra ~/catan-rank/runs/c01-head-t003/loop_c01_head.pt (search-head-done DONE.json; gate-a1.json PASS: top-1 0.7697
# vs u158 0.7420, value identity) and its frozen trunk ~/catan-rank/runs/loop-c01-value-a2/loop_c01_value.pt.
HEAD = 'checkpoints/c01h/loop_c01_head.pt'
TRUNK = 'checkpoints/c01h/loop_c01_value.pt'
PINS = {HEAD: 'becd99474fd68e94c93564446dc64d1c87be7e2d22a8210fa620f46bbacceaa5',
        TRUNK: 'e9e499332feffa5fd9c39e601367c5ff65cf5eff4bd3f716cd4b2a13cc4d727d'}
PRIOR_IDENTITY = 'search-head-prior-v1'


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SearchHead:
    """The frozen trunk + head in torch (CPU, float32): ``scores(v3_rows_f16)`` -> one float per row."""

    def __init__(self, head_blob, trunk_blob, *, head_sha256=None, trunk_sha256=None):
        import torch
        import tiles_v3
        from search_head import make_head
        if head_blob.get('kind') != 'search-head' or head_blob.get('smoke') or trunk_blob.get('smoke'):
            raise ValueError('expected a non-smoke search-head checkpoint and trunk')
        if trunk_blob.get('encoder') != 'v3' or head_blob['trunk'].get('encoder') != 'v3':
            raise ValueError('the head prior needs an encoder-v3 trunk')
        if trunk_sha256 is not None and head_blob['trunk']['pt_sha256'] != trunk_sha256:
            raise ValueError('the head was not trained on this trunk')
        self.torch = torch
        self.trunk = tiles_v3.make_net_v3(torch, size=trunk_blob.get('size'))
        self.trunk.load_state_dict(trunk_blob['state'])
        self.trunk.eval()
        self.d = self.trunk.norm.normalized_shape[0]
        if head_blob['d'] != self.d:
            raise ValueError('head width differs from the trunk')
        self.head = make_head(torch, self.d)
        self.head.load_state_dict(head_blob['head_state'])
        self.head.eval()
        for p in [*self.trunk.parameters(), *self.head.parameters()]:
            p.requires_grad_(False)
        self.mean, self.sd = trunk_blob['mean'].float(), trunk_blob['sd'].float()
        self._pooled = None
        self.trunk.norm.register_forward_hook(lambda _m, _i, out: setattr(self, '_pooled', out))
        self.identity = {'prior': PRIOR_IDENTITY, 'head_sha256': head_sha256, 'trunk_sha256': trunk_sha256,
                         'arm': head_blob.get('arm'), 'temperature': (head_blob.get('recipe') or {}).get('temperature')}

    def features(self, x16):
        """Pooled trunk tokens (float16, as ``search_head.Trunk.features`` caches them) of float16 v3 rows."""
        import numpy as np
        torch = self.torch
        with torch.no_grad():
            xb = (torch.from_numpy(np.asarray(x16, np.float32)) - self.mean) / self.sd
            self.trunk(xb)
            pooled, self._pooled = self._pooled, None
            return pooled.float().numpy().astype(np.float16)

    def scores(self, x16):
        import numpy as np
        torch = self.torch
        feats = self.features(x16)
        with torch.no_grad():
            return self.head(torch.from_numpy(np.asarray(feats, np.float32))).squeeze(-1).double().tolist()


@lru_cache(maxsize=1)
def load_head(head: str = HEAD, trunk: str = TRUNK) -> SearchHead:
    """The pinned head on its pinned trunk (one per process; both sha256-verified)."""
    digests = {}
    for rel in (head, trunk):
        path = ROOT / rel
        if rel not in PINS:
            raise ValueError(f'unpinned search-head file {rel!r}')
        if not path.exists():
            raise ValueError(f'{rel}: missing (copy it from Ultra and verify sha256 {PINS[rel][:16]}...)')
        digests[rel] = _sha256(path)
        if digests[rel] != PINS[rel]:
            raise ValueError(f'{rel}: sha256 {digests[rel]} differs from the pin')
    import torch
    load = lambda rel: torch.load(ROOT / rel, weights_only=False, map_location='cpu')   # noqa: E731
    return SearchHead(load(head), load(trunk), head_sha256=digests[head], trunk_sha256=digests[trunk])


def bound_context(bot):
    """The decision's bound encoder-v3 context object (``search_record._context`` without the JSON round trip)."""
    rows = getattr(getattr(bot, 'net', None), 'rows', None)
    ctx = getattr(rows, 'ctx', None)
    if ctx is None:
        ctx = getattr(getattr(rows, 'reference', None), 'ctx', None)
    if ctx is None:
        raise ValueError('the head prior needs the bound encoder-v3 decision context')
    return ctx


def v3_rows(rows, ctx):
    """float16 v3 rows exactly as ``search_head.Trunk.rows`` rebuilds them from the recorded float16 v2 rows."""
    import numpy as np
    from encoding_v3 import extend
    x = np.asarray(rows, np.float64).astype(np.float16)
    return np.asarray(extend(x, ctx), np.float64).astype(np.float16)


def head_prior(head, rows, specs, scored, moves, ctx):
    """First-move log scores over ``moves`` from the head (``search_record.tile`` rows and per-plan specs)."""
    def first(seq):   # joint_rank.first (kept torch-free)
        return seq[0] if seq else {'type': 'end_turn'}

    live = sorted({k for spec in specs if spec is not None for _w, won, k in spec if not won})
    at = {k: i for i, k in enumerate(live)}
    s = head.scores(v3_rows([rows[k] for k in live], ctx)) if live else []
    plan = []
    for spec in specs:
        rows_w = [] if spec is None else [(w, at[k]) for w, won, k in spec if not won]
        plan.append(None if not rows_w else sum(w * s[i] for w, i in rows_w) / sum(w for w, _ in rows_w))
    groups = {}
    for (seq, _v, _w), score in zip(scored, plan, strict=True):
        if score is not None:
            groups.setdefault(moves.index(first(seq)), []).append(score)
    logit = {}
    for m, v in groups.items():
        peak = max(v)
        logit[m] = peak + math.log(sum(math.exp(u - peak) for u in v))
    if logit:
        peak = max(logit.values())
        norm = peak + math.log(sum(math.exp(v - peak) for v in logit.values()))
        logit = {m: v - norm for m, v in logit.items()}
    lo, hi = (min(logit.values()), max(logit.values())) if logit else (0.0, 0.0)
    out = [logit.get(i, lo) for i in range(len(moves))]
    for (seq, _v, _w), score in zip(scored, plan, strict=True):
        if score is None:   # wins at once (no live rows): never penalized
            out[moves.index(first(seq))] = hi
    return out


def _decisive(scored, cap):
    """``vpto_perf_picker.decisive``: the fast seat's own skip rule (the prior cannot change the pick)."""
    from scripts.vpto_perf_picker import decisive
    return decisive(scored, cap)


class HeadPriorMixin:
    """In front of the fast v3 planner class: the capped re-rank prior comes from ``search_head`` over the plans'
    afterstate rows instead of u158 (menu, u158 beam, value net, cap and weight unchanged)."""

    search_head = None
    _head_cap = None

    def admission_identity(self):
        out = super().admission_identity()   # a head-beam arm may run with no head loaded (vpto_head_beam)
        return out if self.search_head is None else {**out, 'search_head_prior': self.search_head.identity}

    def _pick(self, view, seat, fixed=True):
        if not fixed or not self.ranking or not self.enabled or self._head_cap is not None:
            return super()._pick(view, seat, fixed)
        self._head_cap = {'scorings': [], 'open': None, 'raw': None, 'ctx': bound_context(self)}
        try:
            return super()._pick(view, seat, fixed)
        finally:
            self._head_cap = None

    def _logits(self, rows):
        out = super()._logits(rows)
        cap = self._head_cap
        if cap is not None and cap['open'] is not None:
            cap['open']['calls'].append((list(rows), list(out)))
        return out

    def _score_steals(self, seat, seqs, base_world):
        cap = self._head_cap
        if cap is not None and cap['open'] is not None:
            cap['open']['steals'].append((base_world, list(seqs)))
        return super()._score_steals(seat, seqs, base_world)

    def _score_sequences(self, view, seat, seqs, base_world=None):
        cap = self._head_cap
        if cap is None or cap['open'] is not None:
            return super()._score_sequences(view, seat, seqs, base_world)
        cap['open'] = entry = {'calls': [], 'steals': [], 'view': view, 'seat': seat}
        try:
            entry['out'] = super()._score_sequences(view, seat, seqs, base_world)
        finally:
            cap['open'] = None
        cap['scorings'].append(entry)
        return entry['out']

    def _argmax(self, scored):
        cap = self._head_cap
        if cap is not None and cap['open'] is None:
            if cap['raw'] is None:
                cap['raw'] = next((e for e in cap['scorings'] if e['out'] is scored), None)
            if self.context is not None and self.prior is None and not _decisive(scored, self.cfg['max_penalty']):
                self.prior = self.context.actions, self._head_scores(scored)
        return super()._argmax(scored)

    def _head_scores(self, scored):
        from scripts.search_record import tile
        cap = self._head_cap
        entry = cap['raw']
        if entry is None:
            raise ValueError('the head prior did not see the scoring call of this ranked pick')
        raw = entry['out']
        if [id(s) for s, *_ in raw] != [id(s) for s, *_ in scored]:
            raise ValueError('the ranked argmax plans differ from the captured scoring call')
        if 'tiled' not in entry:
            steals = entry['steals'][0] if entry['steals'] else None
            entry['tiled'] = tile(entry['view'], entry['seat'], raw, entry['calls'], steals)
        rows, specs = entry['tiled']
        return head_prior(self.search_head, rows, specs, scored, list(self.context.actions), cap['ctx'])


@lru_cache(maxsize=8)
def head_class(base):
    from scripts.vpto_perf_picker import LazyPicker
    if not issubclass(base, LazyPicker):
        raise TypeError('the head prior wraps the fast (lazy picker) v3 planner')
    return type('HeadPriorVPTOv3', (HeadPriorMixin, base), {})


def make_head_planner(arg, rng, dtype=None):
    """``vpto_perf_v3.make_fast_planner(arg, rng, dtype)`` (same build, float32 attestation and global kernel) with
    the pinned search head as its re-rank prior. ``dtype`` as ``make_fast_planner``."""
    from scripts.vpto_perf_v3 import make_fast_planner
    bot = make_fast_planner(arg, rng) if dtype is None else make_fast_planner(arg, rng, dtype)
    bot.__class__ = head_class(type(bot))
    bot.search_head = load_head()
    return bot


def traces(stem: str, seed: int, games: int, dtype: str) -> list[str]:
    """``vpto_perf_v3.traces`` for this seat itself (``openhex_arena.bind_tiles`` qualification)."""
    import json
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [make_head_planner(stem, random.Random(s * 17 + i + 1), dtype) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def make_r16_vp_to_v3_head_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: ``vpto_perf_v3.make_r16_vp_to_v3_fast_seat`` with the head prior; same counted bridge,
    seat seed and derived seeds (``decide_counted.policy_seat`` on the Release 14 policy)."""
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    make_head_planner(arg, random.Random(0))   # fail closed at seat construction

    def factory(derived_seed):
        return make_head_planner(arg, random.Random(derived_seed))

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)
