"""Plans proposed by Release 24's playout network instead of u158. Opt-in: the arms ``r20_closer_dc.WITHOUT_U158``.

u158 has two jobs in Release 24: it proposes whole-turn plans that are added to the plans the value net scores, and it lowers a
plan's score a little when it dislikes the first move. Here:

* **proposals** come from the small network that already plays the look-ahead's games (``lookahead.NET``). The beam is the same:
  width 4, depth 5, same rules for what may be proposed. A move's score is log-softmax(p / ``TEMPERATURE``) over the moves of a
  position, with p the network's own win chance after the move. It sees our cards, public facts and our expected hands of the
  others (``lookahead.Bridge.set_view``), as in the look-ahead, and never compares its values with the value net's;
* **the nudge** is gone: a plan's score is the value net's, with the road bias;
* **u158 is not loaded**: its file is never opened and any use of it raises (``vpto_head_beam.AbsentU158``).

Offline on 120 Release 24 games this was not shown to be as good as Release 24, nor worse (catan-ai #670, 2026-12-24).

The network and the playout sources are Release 24's pinned ones. The entry that reads out move values is a library of its own
(``native/proposer``), so Release 24's library stays as it was screened: ``python scripts/net_proposer.py build``.
"""
from __future__ import annotations

import ctypes as C
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from scripts import lookahead as la  # noqa: E402

SOURCE = ROOT / 'native' / 'proposer' / 'proposer.cpp'
LIBRARY = SOURCE.parent / 'build' / 'libproposer.dylib'
SOURCES_SHA256 = 'ca4dd600cd78a3deb3288a2f5621f3a37694dfabbc54187d16d9b0cec30bb46c'
TEMPERATURE = 0.03                                          # of the earlier search-head work, not tuned here
UNKNOWN = 0.2                                               # a move the network has no value for ranks this far below its worst one
CAP = 600


def sources():
    """What the library is made of: this entry and Release 24's pinned playout sources, which must be as screened."""
    if la.sources() != la.SOURCES_SHA256:
        raise ValueError(f'{la.SOURCE}: not the pinned playout sources')
    return hashlib.sha256(SOURCE.read_bytes() + la.SOURCES_SHA256.encode()).hexdigest()


def build():
    import subprocess
    made = sources()
    LIBRARY.parent.mkdir(exist_ok=True)
    tmp = LIBRARY.with_suffix(f'.{os.getpid()}.tmp')
    subprocess.run(['clang++', *la.FLAGS, str(SOURCE), '-framework', 'Accelerate', '-o', str(tmp)], check=True)
    os.replace(tmp, LIBRARY)
    LIBRARY.with_suffix('.json').write_text(json.dumps({'sources': made, 'binary': la._sha(LIBRARY)}))


@lru_cache(maxsize=1)
def library():
    if sources() != SOURCES_SHA256:
        raise ValueError(f'{SOURCE}: not the pinned proposer source')
    note = LIBRARY.with_suffix('.json')
    if not (LIBRARY.exists() and note.exists()):
        raise FileNotFoundError(f'{LIBRARY} is missing; build it with: python scripts/net_proposer.py build')
    if json.loads(note.read_text()) != {'sources': SOURCES_SHA256, 'binary': la._sha(LIBRARY)}:
        raise ValueError(f'{LIBRARY} was not built from these sources; run: python scripts/net_proposer.py build')
    lib, p, i = C.CDLL(str(LIBRARY)), C.c_void_p, C.c_int
    for name, out, args in (('la_new', p, [C.c_char_p]), ('la_free', None, [p]), ('la_board', None, [p] * 6),
                            ('la_view', i, [p] * 4), ('pr_moves', i, [p, i, p, p, i])):
        f = getattr(lib, name)
        f.restype, f.argtypes = out, args
    return lib


class Moves(la.Bridge):
    """The playout network at one seat, asked for the value of each next move. Holds its own copy of the checked network."""

    library = staticmethod(library)

    def values(self, roads=0):
        """{move code: the network's win chance after it, with the best continuation} at the view last set."""
        code, value = (C.c_int * CAP)(), (C.c_float * CAP)()
        n = self.library().pr_moves(self.handle, roads, code, value, CAP)
        if n > CAP:
            raise la.PlayoutError(f'{n} candidate moves do not fit into {CAP}')
        best = {}
        for k in range(n):
            best[code[k]] = max(best.get(code[k], -1.), value[k])
        return best

    def code(self, action):
        if action['type'] == 'end_turn':
            return la.END << 16
        try:
            return self.encode([action])[0]
        except ValueError:                                  # a player trade: never proposed by the beam
            return None


def log_scores(values, temperature=TEMPERATURE):
    """log-softmax(p / temperature); a move without a value ranks below every other."""
    known = [v for v in values if v is not None]
    if not known:
        return [0.] * len(values)
    x = [(min(known) - UNKNOWN if v is None else v) / temperature for v in values]
    peak = max(x)
    norm = peak + math.log(sum(math.exp(v - peak) for v in x))
    return [v - norm for v in x]


@lru_cache(maxsize=1)
def _picker():
    from scripts.vpto_head_beam import _picker as without_model

    class NetPicker(without_model()):
        """``LazyPicker`` without u158: the playout network ranks the beam's moves, and nothing is subtracted for a first move."""

        playout_net = None
        _root = None

        def _extend(self, view, base):
            self._root = self._world(view)                  # the moves tried here do not change what we expect the others to hold
            try:
                return super()._extend(view, base)
            finally:
                self._root = None

        def scores(self, view, moves, root):
            self.proposer_stats['asked'] += 1
            if self.playout_net.set_view(view, self._root) is None:
                self.proposer_stats['no_deal'] += 1         # no deal fits our estimate: no opinion, the order stays
                return [0.] * len(moves)
            value = self.playout_net.values(int(view.free_roads) if view.phase == 'free_roads' else 0)
            found = [value.get(self.playout_net.code(a)) for a in moves]
            self.proposer_stats['unknown'] += sum(v is None for v in found)
            return log_scores(found)

        def _argmax(self, scored):
            if self.prior is not None:
                raise RuntimeError('a first-move nudge in a seat without one')
            return super(_lazy(), self)._argmax(scored)     # past the step that would ask u158 for its nudge

        def admission_identity(self):
            return {**super().admission_identity(), 'proposer': {
                'by': 'playout network', 'network_sha256': la.NET_SHA256, 'sources_sha256': SOURCES_SHA256,
                'binary_sha256': json.loads(LIBRARY.with_suffix('.json').read_text())['binary'], 'temperature': TEMPERATURE,
                'width': self.cfg['width'], 'depth': self.cfg['depth'], 'nudge': 'none', 'u158_loaded': loaded(self)}}

    return NetPicker


def _lazy():
    from scripts.vpto_perf_picker import LazyPicker
    return LazyPicker


def loaded(bot):
    from scripts.vpto_head_beam import AbsentU158
    return not isinstance(bot.model, AbsentU158)


def without_u158():
    """Inside the block a planner is built without u158; its file is never opened."""
    from scripts.vpto_head_beam import no_u158
    return no_u158()


@lru_cache(maxsize=4)
def _class(fast):
    from scripts.vpto_perf_v3 import OfferMixinV3
    bases = fast.__bases__
    if len(bases) != 3 or bases[0] is not OfferMixinV3 or bases[2] is not _lazy():
        raise TypeError('the proposer goes into the fast (lazy picker) v3 planner')
    return type('NetProposedVPTOv3', (OfferMixinV3, bases[1], _picker()), {})


def attach(bot):
    """Let the playout network propose, in place: right after ``vpto_perf_v3.make_fast_planner``, before any other mixin."""
    from scripts.vpto_trade_rules import rebind_choose
    if loaded(bot):
        raise ValueError('the seat was built with u158')
    bot.__class__ = _class(type(bot))
    bot.playout_net = Moves()                                     # the network is in memory from here on
    bot.proposer_stats = {'asked': 0, 'no_deal': 0, 'unknown': 0}
    return rebind_choose(bot)


if __name__ == '__main__':
    if sys.argv[1:] != ['build']:
        raise SystemExit('usage: net_proposer.py build')
    build()
