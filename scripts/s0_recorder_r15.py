"""Distillation S0 round 2: the reviewed S0 recorder (``scripts/s0_recorder.py``, unchanged) playing Release 15.

Release 15 is Release 14 (``planner_hybrid_158k_d12``: Release 13 with the D1+D2 development-card mixin,
``devcard_planner.make``) with the pinned t15c value net in ``self.net``, built by
``value_swap_seat.make_planner(STEM, rng, dtype, base=R14_BASE)``, the constructor the Release 15 OpenHex seat
(``make_r15_seat``) uses per game. ``s0_recorder`` hard-codes Release 13 (``POLICY``, ``make_bots`` and a recording
subclass of ``ServingPlanner``), so this opt-in module

* builds each seat with that constructor (same rng convention ``bot_rng_seed``) and, to record, re-classes the built
  bot to ``recording_class(type(bot))``: the composed D1+D2 class plus read-only hooks on the outermost layer, so the
  capture sees the whole Release 14 decision (D2 follow-ups, pre-roll knights, the memoised redecision) and every
  value-net call including D2's steal plans;
* runs ``s0_recorder.run``/``play``/``main`` unchanged inside ``release15()``, which rebinds only the module globals
  ``POLICY`` and ``make_bots`` for the call and restores them after. The sidecar schema, search record, afterstate
  layout, manifest, join check and every pin and fail-closed check are the reviewed code's.

Differences from Release 13 that the hooks handle (each fails closed):

* D2 scores steal plans (``[knight, move_robber, steal]``) in a second value-net call (``_score_steals``): one row
  per resource the victim's card-counted hand holds that does not win at once, weight n/total. The recorder
  recomputes those weights and requires the reconstructed value to equal the served value bit for bit, then lays
  every plan's rows out in the scored-plan order the picker saw (``afterstates.npz`` keeps its meaning: rows per
  plan with weights; a plan that wins at once has none).
* D2's follow-up steps and pre-roll knights decide outside the ranked picker; they record as ``skipped``/``served``
  (no plans), as Release 13's served rules do. D2's redecision reuses the memoised pick, so it records once.

Usage (round 2 bulk, experiments/s0-r15.json):

    CATAN_TILES_ACCEL=1 .venv/bin/python scripts/cython_run.py -- .venv/bin/python scripts/s0_recorder_r15.py \\
        --config experiments/s0-r15.json --tiles-dtype float32 --afterstates --shard train 0 --out runs/s0-r15/train/000
    .venv/bin/python scripts/s0_recorder_r15.py --verify runs/s0-r15/train/000
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import s0_recorder as rec  # noqa: E402

STEM = 'checkpoints/value-t15c'
BASE = 'planner_hybrid_158k_d12'
POLICY = f'{BASE}+value-t15c'   # Release 15 (daemon release r15); manifest policy and replay player names
_CLASSES = {}


def recording_class(base, afterstates=False):
    """``base`` (the composed Release 14 class of a built bot) with read-only recording hooks, cached per class."""
    from catan_ai.devcard_planner import DevCardMixin
    from catan_ai.purchase_scoring import _sigmoid
    from scripts.joint_rank import ServingPlanner, adjust
    if not (issubclass(base, DevCardMixin) and issubclass(base, ServingPlanner) and base.D1 and base.D2):
        raise ValueError('Release 15 recorder wraps only the D1+D2 ServingPlanner')
    key = (base, bool(afterstates))
    if key in _CLASSES:
        return _CLASSES[key]

    class RecordingR15(base):
        capture = None
        keep_afterstates = afterstates
        _scoring = None
        _spy_calls = None
        _steal_spans = None

        def choose(self, view, seat):
            self.capture = {'argmax': [], 'picks': [], 'expansion': None, 'afterstates': None}
            try:
                action = super().choose(view, seat)
                self.last_capture = self.capture
            finally:
                self.capture = None
            return action

        def _expansion(self, view, seat):
            forced = super()._expansion(view, seat)
            if self.capture is not None:
                self.capture['expansion'] = forced
            return forced

        def _pick(self, view, seat, fixed=True):
            memo = self._pick_memo   # DevCardMixin memo: a repeat of this decision's pick searches nothing
            hit = memo is not None and memo[0] == (id(view), seat, len(view.events), view.phase)
            pick = super()._pick(view, seat, fixed)
            if self.capture is not None and fixed and self.ranking and not hit:
                self.capture['picks'].append((view.actions, pick))
            return pick

        def _score_sequences(self, view, seat, seqs, base_world=None):
            if self.capture is None or not self.keep_afterstates:
                return super()._score_sequences(view, seat, seqs, base_world)
            calls, inner = [], self._logits

            def spy(rows):
                logits = inner(rows)
                calls.append((list(rows), logits))
                return logits
            self._logits, self._spy_calls, self._steal_spans = spy, calls, {}
            try:
                out = super()._score_sequences(view, seat, seqs, base_world)
                steals = self._steal_spans
            finally:
                del self._logits
                self._spy_calls = self._steal_spans = None
            steal_calls = steals.pop('_calls', [])
            plain_calls = [c for i, (c, _) in enumerate(calls) if i not in steal_calls]
            if len(plain_calls) > 1 or len(steal_calls) > 1:
                raise ValueError('afterstate rows came from more than one call per kind')
            plain = [r for r in out if id(r[0]) not in steals]
            plain_rows = plain_calls[0] if plain_calls else []
            spans = iter(rec.plan_spans(view, seat, plain))
            if sum(n for n, _ in rec.plan_spans(view, seat, plain)) != len(plain_rows):
                raise ValueError('afterstate rows do not tile the scored plans')
            steal_rows = calls[steal_calls[0]][0] if steal_calls else []
            rows, layout, at = [], [], 0
            for seq, _value, _world in out:
                if id(seq) in steals:
                    first, n, weights = steals[id(seq)]
                    rows.extend(steal_rows[first:first + n])
                else:
                    n, weights = next(spans)
                    rows.extend(plain_rows[at:at + n])
                    at += n
                layout.append((n, weights))
            if len(rows) != len(plain_rows) + len(steal_rows):
                raise ValueError('afterstate rows do not tile the scored plans')
            self._scoring = (out, rows, layout)
            return out

        def _score_steals(self, seat, seqs, base_world):
            if self._steal_spans is None:
                return super()._score_steals(seat, seqs, base_world)
            n0 = len(self._spy_calls)
            out = super()._score_steals(seat, seqs, base_world)
            if len(self._spy_calls) - n0 > 1:
                raise ValueError('steal scoring made more than one value-net call')
            values = list(self._spy_calls[n0][1]) if len(self._spy_calls) > n0 else []
            at = 0
            for seq, value, _world in out:
                spec = steal_spec(seq, seat, base_world)
                if spec is None:
                    raise ValueError('a scored steal plan is illegal on the recorder replay')
                live = [w for w, won in spec if not won]
                if all(won for _, won in spec):
                    rebuilt = math.inf
                else:
                    it = iter(values[at:at + len(live)])
                    p = sum(w * (1.0 if won else _sigmoid(next(it))) for w, won in spec)
                    rebuilt = math.log(max(p, 1e-12) / max(1.0 - p, 1e-12))
                if rebuilt != value:
                    raise ValueError('reconstructed steal weights do not reproduce the served value')
                self._steal_spans[id(seq)] = (at, len(live), live)
                at += len(live)
            if at != len(values):
                raise ValueError('steal rows do not tile the scored steal plans')
            if len(self._spy_calls) > n0:
                self._steal_spans['_calls'] = [n0]
            return out

        def _argmax(self, scored):
            if (self.capture is not None and self.prior is not None and self.keep_afterstates
                    and not self.capture['argmax']):
                if self._scoring is None or self._scoring[0] is not scored:
                    raise ValueError('ranked argmax did not receive the captured scoring call')
                self.capture['afterstates'] = self._scoring[1:]
            if self.capture is not None and self.prior is not None:
                moves, scores = self.prior
                self.capture['argmax'].append(([(seq, value) for seq, value, _ in scored], tuple(moves),
                                               list(scores), adjust(scored, moves, scores, self.cfg)))
            return super()._argmax(scored)

    RecordingR15.__name__ = RecordingR15.__qualname__ = f'RecordingR15_{base.__name__}'
    _CLASSES[key] = RecordingR15
    return RecordingR15


def steal_spec(seq, seat, base_world):
    """[(n/total, wins at once)] per resource in the victim's card-counted hand, in ``RESOURCES`` order, exactly as
    ``DevCardMixin._score_steals`` builds them; None where it skips the plan (illegal or an empty hand)."""
    from catan_ai.engine import RESOURCES
    g = base_world.clone()
    for a in seq:
        if a not in g.legal_actions(seat):
            return None
        if a is not seq[-1]:
            g.apply_trusted(seat, a)
    victim = seq[-1]['victim']
    hand = dict(g.players[victim].resources)
    total = sum(n for n in hand.values() if n > 0)
    if total <= 0:
        return None
    spec = []
    for r in RESOURCES:
        n = hand.get(r, 0)
        if n <= 0:
            continue
        child = g.clone()
        child.players[victim].resources = {x: int(x == r) for x in hand}
        child.apply_trusted(seat, seq[-1])
        child.players[victim].resources = {x: max(0, hand[x] - (x == r)) for x in hand}
        spec.append((n / total, child.winner == seat))
    return spec


def make_bots(seed, *, record, tiles_dtype='float64', afterstates=False):
    """Four Release 15 bots (``value_swap_seat.make_planner`` on Release 14, rng ``bot_rng_seed``); ``record``
    re-classes each built bot to its recording subclass (same instance, weights and rng)."""
    from scripts.value_swap_seat import R14_BASE, make_planner
    if R14_BASE != BASE:
        raise ValueError('Release 14 base moved; re-declare the Release 15 recorder')
    bots = []
    for i in range(4):
        bot = make_planner(STEM, random.Random(rec.bot_rng_seed(seed, i)), tiles_dtype, base=BASE)
        if record:
            bot.__class__ = recording_class(type(bot), afterstates)
        bots.append(bot)
    return bots


@contextmanager
def release15():
    """``s0_recorder`` with Release 15 bound as its policy for the duration of the block (restored after)."""
    saved = rec.POLICY, rec.make_bots
    rec.POLICY, rec.make_bots = POLICY, make_bots
    try:
        yield rec
    finally:
        rec.POLICY, rec.make_bots = saved


def check_config(cfg):
    """The config's value swap must be this module's Release 15 (stem, base and pinned hashes)."""
    from scripts.value_swap_seat import PINS
    swap = cfg.get('value_swap') or {}
    arm, npz, meta, pt = PINS[STEM]
    if (cfg.get('policy') != POLICY or swap.get('stem') != STEM or swap.get('base') != BASE
            or swap.get('value_arm') != arm or swap.get('npz_sha256') != npz or swap.get('meta_sha256') != meta
            or swap.get('pt_sha256') != pt):
        raise ValueError('config does not declare the pinned Release 15 value swap')


ROUND1_ARMS = ('t12s', 't15c')
OPTIONS = ('--config', '--out', '--tiles-dtype', '--shard', '--afterstates', '--verify', '--compare')


# experiments/tiles-policy-head.json as reviewed at d38f69eb (Codex PASS); tiles_policy_eval receipts record it
ROUND1_DECLARATION_SHA256 = '2b3d2a7fe6e9bd1a6d5f8483498af9bc456872bfdfbc7f0fd2926ee179c4001b'
ROUND1_MODES = ('s0dev', 'value')


def check_round1(cfg, root=ROOT):
    """The round 1 gate is met: ``gate.round1_pass.arms`` names >= 1 arm, and for each named arm its declared
    receipts (``gate.receipts[arm]``) are exactly one ``s0dev`` and one ``value`` report of
    ``scripts/tiles_policy_eval.py``, each at its pinned sha256 (``gate.round1_pass.receipts``), both for that arm,
    on the same checkpoint (``model_sha256``), under the reviewed round 1 declaration (``declaration_sha256``),
    with ``pass`` true and ``smoke`` and ``checkpoint_smoke`` explicitly false."""
    import hashlib
    import json
    gate = cfg.get('gate') or {}
    met = gate.get('round1_pass') or {}
    arms, pins = met.get('arms'), met.get('receipts') or {}
    if not isinstance(arms, list) or not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ROUND1_ARMS):
        raise ValueError('round 1 gate not met: gate.round1_pass.arms names no passing round 1 arm')
    for arm in arms:
        paths = (gate.get('receipts') or {}).get(arm)
        if not isinstance(paths, list) or len(paths) != len(ROUND1_MODES) or len(set(paths)) != len(paths):
            raise ValueError(f'round 1 gate not met: arm {arm} does not declare one receipt per mode')
        reports = {}
        for path in paths:
            if path not in pins:
                raise ValueError(f'round 1 gate not met: {path} is not pinned')
            raw = (Path(root) / path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != pins[path]:
                raise ValueError(f'round 1 gate not met: {path} differs from its pin')
            report = json.loads(raw)
            mode = report.get('mode')
            if mode not in ROUND1_MODES or mode in reports:
                raise ValueError(f'round 1 gate not met: {path} mode {mode!r} is missing, unknown or repeated')
            if (report.get('arm') != arm or report.get('declaration_sha256') != ROUND1_DECLARATION_SHA256
                    or report.get('pass') is not True or report.get('smoke') is not False
                    or report.get('checkpoint_smoke') is not False
                    or not isinstance(report.get('model_sha256'), str) or len(report['model_sha256']) != 64):
                raise ValueError(f'round 1 gate not met: {path} is not a full passing {arm} report under the '
                                 'reviewed round 1 declaration')
            reports[mode] = report
        if set(reports) != set(ROUND1_MODES) or len({r['model_sha256'] for r in reports.values()}) != 1:
            raise ValueError(f'round 1 gate not met: arm {arm} receipts are not one s0dev and one value report '
                             'of the same checkpoint')


def parse(argv):
    """The reviewed recorder's options, parsed strictly: exact long options only (no ``--opt=value``, no
    abbreviations), each at most once, so the parsed config is the only config."""
    import argparse
    seen = set()
    for token in argv:
        if token.startswith('--'):
            if '=' in token or token not in OPTIONS:
                raise ValueError(f'refused option form {token!r}: use the exact long option and a separate value')
            if token in seen:
                raise ValueError(f'repeated option {token}')
            seen.add(token)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--tiles-dtype', choices=('float32', 'float64'), default='float32')
    parser.add_argument('--shard', nargs=2, metavar=('ROLE', 'INDEX'))
    parser.add_argument('--afterstates', action='store_true')
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--compare', type=Path, nargs=2)
    args = parser.parse_args(argv)
    if (args.verify or args.compare) and (args.config or args.out or args.shard or args.afterstates
                                         or (args.verify and args.compare)):
        raise ValueError('--verify / --compare are read-only and take no production options')
    return args


def check_production(config_path):
    """Everything a production dispatch needs from the effective config; returns its bytes' sha256."""
    import hashlib
    import json
    raw = Path(config_path).read_bytes()
    cfg = json.loads(raw)
    check_config(cfg)
    if cfg.get('status') != 'ready':
        raise ValueError(f'config status {cfg.get("status")!r}: only a ready declaration is produced')
    check_round1(cfg)
    return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    import json
    args = parse(sys.argv[1:] if argv is None else list(argv))
    if args.verify:
        print(json.dumps({'rows': rec.verify_join(args.verify / 'replay.actions.jsonl.gz',
                                                  args.verify / 'sidecar.jsonl')}))
        return
    if args.compare:
        print(json.dumps(rec.compare_runs(*args.compare), indent=1))
        return
    if args.config is None or args.out is None:
        raise ValueError('a production run needs --config and --out')
    digest = check_production(args.config)
    shard = None if args.shard is None else (args.shard[0], int(args.shard[1]))
    with release15():
        m = rec.run(args.config, args.out, args.tiles_dtype, shard, args.afterstates)
    if m['config_sha256'] != digest:
        raise ValueError('config changed between the gate check and the run; discard this shard')
    print(json.dumps({k: m[k] for k in ('replay', 'sidecar', 'truncated', 'elapsed_s')}))


if __name__ == '__main__':
    main()
