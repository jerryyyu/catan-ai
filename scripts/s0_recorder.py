"""Distillation Stage 0: record Release 13 search scores as a training-only sidecar beside a native replay.

The recorder never changes play. ``RecordingPlanner`` subclasses the served ``ServingPlanner``
(``hybrid_serving.make_hybrid(PRIMARY)``) and only observes its existing hooks; it recomputes the
ranking adjustment from the same pure function (``joint_rank.adjust``) and fails closed if its
reconstruction of the selected plan differs from the plan the served code returned. Recorded and
unrecorded games on the same seeds have identical action traces (tests/test_s0_recorder.py).

Outputs, per run directory (``--out``, refused if it exists):

* ``replay.actions.jsonl.gz``: the canonical native move record (``direct_shards`` ``catan-action-record-v2``,
  one line per game, written by ``direct_shards._verified_record``). ``Game.new(players, seed)`` plus these
  actions rebuilds every state, so ``joint_native`` regenerates training tensors from public replay data.
* ``sidecar.jsonl``: one row per engine decision (``SCHEMA``), training only. Never part of player-facing state.
* ``manifest.json``: replay and sidecar SHA-256, producer revision, policy and checkpoint hashes, feature
  convention, dtype, seed split, per-game outcomes and trace hashes, truncation count, elapsed time.

Join key: ``(game_id, decision_index, seat)``. ``game_id`` is ``"<seed>:r<rotation>"``; Release 13 self-play
puts the same policy in all four seats, so rotation is always 0. ``decision_index`` is the zero-based index
into the replay's ``actions`` list, which holds every engine decision including forced ones.

Sidecar row (all decisions):

* ``legal_actions``: the canonical engine payloads ``game.legal_actions(seat)`` in engine order; a menu index
  is a position in this list (``end_turn`` included when legal).
* ``menu_size``: ``len(legal_actions)``. ``action``, ``submitted``: the submitted payload and its zero-based menu
  index, ``null`` when the payload is not a menu entry: the engine accepts ``offer_trade`` proposals that
  ``legal_actions`` does not enumerate (the T switch's offers).
* ``obs_sha256``: SHA-256 of the canonical JSON of ``Observation.from_game(game, seat)`` (``obs_digest``),
  the public actor observation the planner received. No other state enters any recorded field.
* ``kind``: ``searched`` (the ``fixed=True`` ranking picker ran), ``forced`` (one legal action, submitted, not
  searched) or ``skipped`` (decided by another served path named in ``source``: ``setup_net``, ``expansion``
  (runs before the picker, without the prior), ``served`` for robber/discard/roll/trade-response/offer rules).

Search fields, present on every row (field names follow the S1 consumer ``scripts/joint_search_twin.targets``,
#324); unsearched and forced rows have empty lists, ``chosen: null`` and ``overridden: false``:

* ``plans``: the candidate plans in the exact order the final ``RankedPlanner._argmax`` received them, not
  deduplicated (plans may share a first move), each ``{plan, first_move, raw, road_bias, log_prior, penalty,
  final}``. An empty ``plan`` means end_turn; its ``first_move`` is the end_turn menu index (``joint_rank.first``).
* ``first_moves``, ``scores``: the plans' ``first_move`` and ``final``, as ``targets()`` takes them.
* ``chosen``: zero-based index of the plan the picker returned (first maximum of ``final``), ``null`` if none.
* ``overridden``, ``override_reason``: true when the submitted action is not the chosen plan's first move, with
  the served reason: ``end_of_turn_offer`` (empty plan, the T switch proposed a trade), ``development_fallback``
  (empty plan with a development card playable) or ``no_plan`` (nothing scored; the served action stands).

Score units (all natural-log units; non-finite values are written as the strings ``"inf"``/``"-inf"``):

* ``raw``: the released t12s value net's logit (log-odds) that the acting seat wins, after the plan, from
  ``OpenHexTunedPlanner._score_sequences``. For plans ending in a development purchase it is the log-odds of the
  deck-prior-weighted mean win probability (clipped at 1e-12). ``"inf"`` for a plan that wins immediately.
* ``road_bias``: ``ROAD_WEIGHT`` (0.05 logits per pip) times the race-value gain, for finite plans that
  build a road and no settlement; 0 otherwise. Same logit units.
* ``log_prior``: natural-log softmax of the joint model's policy head over the full legal menu (not over the
  plans), read at the plan's first move, with the #306 setup convention (``screened_context``).
* ``penalty``: ``min(max_penalty, prior_weight * (max plan log_prior - log_prior))`` with
  ``hybrid_serving.PICKER`` (0.15, 0.05); in logits, >= 0.
* ``final``: ``raw + road_bias - penalty`` exactly as the last ``_argmax`` saw it (the recorder checks
  ``final == (raw + road) - penalty`` bit for bit; ``road_bias`` is stored as that difference); the picker takes
  the first maximum. An immediate win is ``"inf"`` in ``raw`` and ``final`` (``math.inf`` in production);
  ``targets()`` accepts only finite scores, so the join must treat such rows explicitly.

Bulk runs (``experiments/s0-bulk.json``) tile each declared role block into ``shard_games``-sized shards, one
process and one run directory per shard (``--shard ROLE INDEX``), so collection and ``verify_join`` buffer at
most one shard's rows. Such a config pins ``tiles_accel`` (checked against ``CATAN_TILES_ACCEL`` and the loaded
kernel) and ``fail_on_truncation`` (a truncated game aborts the shard before any artifact is written).

Usage (fixture):

    scripts/cython_run.py -- .venv/bin/python scripts/s0_recorder.py \\
        --config experiments/s0-recorder-fixture.json --out runs/s0-fixture/float32 --tiles-dtype float32
    .venv/bin/python scripts/s0_recorder.py --verify runs/s0-fixture/float32
    .venv/bin/python scripts/s0_recorder.py --compare runs/s0-fixture/float32 runs/s0-fixture/float64

Afterstates (``--afterstates``, pinned by a config's ``afterstates`` key; experiments/tiles-policy-head.json): the
encoder rows the released t12s scored for every plan of every *contested* searched decision (at least two distinct
first moves), captured from the served ``_score_sequences`` call that fed the ranked picker, so a plan-ranking head
trains on exactly the search's afterstates without replaying the corpus. ``afterstates.npz`` holds ``x`` (float16,
the ``direct_shards`` row convention), and per row ``game`` (seed), ``decision`` (decision_index), ``plan`` (index
into that sidecar row's ``plans``) and ``weight`` (1 for a plain plan; the deck-prior weight n/total of each
non-winning card for a plan ending in a development purchase; a plan that wins at once has no row). Off by default:
recorded traces, sidecars and replays are unchanged by the flag (tests/test_s0_recorder.py).
"""
import argparse
import dataclasses
from enum import Enum
import gzip
import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = 'catan-s0-search-sidecar-v1'
POLICY = 'planner_hybrid_158k'
FEATURE_CONVENTION = ('native: Observation.for_policy (public board, own private hand, observed events) with '
                      'card-counted worlds; #306 setup convention (ServingPlanner.screened_context at both joint '
                      'calls); tensors regenerate from the replay via scripts/joint_native.native_rows')


# ------------------------------------------------------------------------------------------------ canonical forms
def canonical(value):
    """A JSON-ready, order-stable form of an observation part (enums by value, sets sorted)."""
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return sorted([canonical(k), canonical(v)] for k, v in value.items())
    if isinstance(value, (set, frozenset)):
        return sorted((canonical(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    raise TypeError(f'no canonical form for {type(value).__name__}')


def _board(board):
    return {'tiles': [[t.q, t.r, canonical(t.resource), t.number, list(t.vertices)] for t in board.tiles],
            'edges': canonical(board.edges), 'ports': canonical(getattr(board, 'ports', ()))}


def obs_digest(obs):
    """SHA-256 of the public actor observation (an ``Observation``; nothing else is accepted)."""
    from catan_ai.observation import Observation
    if type(obs) is not Observation:
        raise TypeError('obs_digest reads only an Observation')
    data = {f.name: (_board(obs.board) if f.name == 'board' else canonical(getattr(obs, f.name)))
            for f in dataclasses.fields(obs)}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else ('inf' if x > 0 else '-inf')


def _first(seq):
    return seq[0] if seq else {'type': 'end_turn'}


# ------------------------------------------------------------------------------------------------ planner
def plan_spans(view, seat, scored):
    """[(n_rows, weights)] per scored plan, in ``OpenHexTunedPlanner._score_sequences`` row order: no row for an
    immediate win, one for a plain plan, one per non-winning deck-prior card for a development purchase."""
    from catan_ai.purchase_scoring import WIN_POINTS, deck_prior
    out, prior = [], None
    for seq, _value, world in scored:
        if world.winner == seat:
            out.append((0, []))
        elif any(a['type'] == 'buy_development' for a in seq):
            prior = deck_prior(view, seat) if prior is None else prior
            total, base = sum(n for _, n in prior), world.players[seat].points
            w = [n / total for card, n in prior if base + (card == 'victory_point') < WIN_POINTS]
            out.append((len(w), w))
        else:
            out.append((1, [1.0]))
    return out


def recording_class(afterstates=False):
    """``ServingPlanner`` with read-only recording hooks (imports torch, so built lazily). ``afterstates`` also
    keeps the encoder rows of the plan scoring call that feeds the ranked picker (never changes a value)."""
    from scripts.joint_rank import ServingPlanner, adjust

    class RecordingPlanner(ServingPlanner):
        capture = None
        keep_afterstates = afterstates
        _scoring = None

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
            pick = super()._pick(view, seat, fixed)
            if self.capture is not None and fixed and self.ranking:
                self.capture['picks'].append((view.actions, pick))
            return pick

        def _score_sequences(self, view, seat, seqs, base_world=None):
            if self.capture is None or not self.keep_afterstates:
                return super()._score_sequences(view, seat, seqs, base_world)
            calls, inner = [], self._logits

            def spy(rows):
                calls.append(list(rows))
                return inner(rows)
            self._logits = spy  # instance attribute shadows the method for this one call only
            try:
                out = super()._score_sequences(view, seat, seqs, base_world)
            finally:
                del self._logits
            rows = [r for call in calls for r in call]
            spans = plan_spans(view, seat, out)
            if len(calls) > 1 or sum(n for n, _ in spans) != len(rows):
                raise ValueError('afterstate rows do not tile the scored plans')
            self._scoring = (out, rows, spans)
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

    return RecordingPlanner


def search_record(capture, view, action, cfg):
    """(kind, source, search) for one decision from a ``RecordingPlanner`` capture; fails closed."""
    picks, calls = capture['picks'], capture['argmax']
    menu = list(view.actions)
    if not picks:
        if calls:
            raise ValueError('ranked argmax outside the plan picker')
        if len(menu) == 1 and action == menu[0]:
            return 'forced', 'single_legal_action', unsearched()
        if view.phase == 'setup_settlement':
            source = 'setup_net'
        elif capture['expansion'] is not None and action == capture['expansion']:
            source = 'expansion'
        else:
            source = 'served'
        return 'skipped', source, unsearched()
    if len(picks) != 1 or len(calls) != 2:
        raise ValueError(f'expected one ranked pick with two argmax calls, got {len(picks)} / {len(calls)}')
    moves, pick = picks[0]
    (raw, moves1, prior, adj_raw), (biased, moves2, prior2, adjusted) = calls
    if not (list(moves) == list(moves1) == list(moves2) == menu) or prior != prior2:
        raise ValueError('picker menu or prior changed within one decision')
    if [s for s, _ in raw] != [s for s, _ in biased] or [s for s, *_ in adjusted] != [s for s, _ in raw]:
        raise ValueError('plan order changed between raw and biased scoring')
    plans, best, selected = [], -math.inf, None
    peak = max((prior[menu.index(_first(s))] for s, _ in raw), default=0.0)
    for i, ((seq, r), (_, b), (_, final, _)) in enumerate(zip(raw, biased, adjusted, strict=True)):
        lp = prior[menu.index(_first(seq))]
        plans.append({'plan': [dict(a) for a in seq], 'first_move': menu.index(_first(seq)),
                      'raw': _num(r), 'log_prior': _num(lp),
                      'road_bias': _num(b - r) if math.isfinite(r) else 0.0,
                      'penalty': _num(min(cfg['max_penalty'], cfg['prior_weight'] * (peak - lp))),
                      'final': _num(final)})
        if final != b - min(cfg['max_penalty'], cfg['prior_weight'] * (peak - lp)):
            raise ValueError('reconstructed penalty differs from the served adjustment')
        if final > best:
            best, selected = final, i
    if (pick is None) != (selected is None) or (pick is not None and raw[selected][0] != pick):
        raise ValueError('reconstructed selection differs from the served pick')
    if pick is None:
        override = 'no_plan'
    elif action == _first(pick):
        override = None
    elif not pick:
        override = 'end_of_turn_offer' if action['type'] == 'offer_trade' else 'development_fallback'
    else:
        raise ValueError(f'submitted {action} differs from the selected plan {pick} with no served reason')
    return 'searched', 'ranked_picker', {'plans': plans, 'first_moves': [p['first_move'] for p in plans],
                                         'scores': [p['final'] for p in plans], 'chosen': selected,
                                         'overridden': override is not None, 'override_reason': override}


def unsearched():
    return {'plans': [], 'first_moves': [], 'scores': [], 'chosen': None, 'overridden': False, 'override_reason': None}


# ------------------------------------------------------------------------------------------------ driver
def bot_rng_seed(seed, seat):
    return seed * 17 + seat + 1  # trace_hash / direct_shards convention


def afterstate_rows(capture, row):
    """[(plan, weight, x)] for a contested searched sidecar row (empty otherwise)."""
    if row['kind'] != 'searched' or len(set(row['first_moves'])) < 2:
        return []
    if capture['afterstates'] is None:
        raise ValueError('contested searched decision without captured afterstates')
    rows, spans = capture['afterstates']
    if len(spans) != len(row['plans']):
        raise ValueError('afterstate spans differ from the recorded plans')
    out, at = [], 0
    for i, ((n, weights), plan) in enumerate(zip(spans, row['plans'], strict=True)):
        if (n == 0) != (plan['raw'] == 'inf'):
            raise ValueError('afterstate span disagrees with an immediate win')
        out.extend((i, w, rows[at + k]) for k, w in enumerate(weights))
        at += n
    return out


def make_bots(seed, *, record, tiles_dtype='float64', afterstates=False):
    """Four Release 13 bots; ``record`` swaps in the recording subclass on the same weights and rng."""
    from catan_ai.bots import make_policy
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.tiles_value import use_tiles_dtype
    from catan_ai import hybrid_serving as hs
    with use_tiles_dtype(tiles_dtype):
        if not record:
            return [make_policy(POLICY, bot_rng_seed(seed, i)) for i in range(4)]
        select_parameter_checkpoint()
        planner, model, digest = hs.resolve(POLICY)
        cls = recording_class(afterstates)
        if not issubclass(cls, planner):
            raise ValueError('recorder does not wrap the served planner')
        bots = []
        for i in range(4):
            bot = cls(random.Random(bot_rng_seed(seed, i)), model, hs.PICKER.copy(), None)
            bot.joint_sha256 = digest
            bots.append(bot)
    return bots


def bot_identity(bot):
    from scripts.direct_shards import _loaded_bot_identity
    from scripts.trace_hash import float32_identity
    nets = {'value_net': getattr(bot, 'net', None), 'setup_net': getattr(bot, 'setup_net', None)}
    out = dict(_loaded_bot_identity(bot), **float32_identity(bot))  # shared keys carry the same net's value
    out.update(joint_sha256=bot.joint_sha256, net_dtypes={k: getattr(n, 'dtype_name', 'float64') for k, n in nets.items()})
    return out


def play(seed, *, record=True, tiles_dtype='float64', max_turns=1000, rotation=0, afterstates=None):
    """One seeded game. Returns (move list, trace sha256, sidecar rows, game, bots). A list ``afterstates``
    receives (seed, decision_index, plan, weight, x) for every contested searched decision."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    bots = make_bots(seed, record=record, tiles_dtype=tiles_dtype, afterstates=afterstates is not None)
    players = [f'{POLICY}-{i}' for i in range(4)]
    game = Game.new(players, seed)
    trace, moves, rows = hashlib.sha256(), [], []
    game_id = f'{seed}:r{rotation}'
    while game.winner is None and game.turn < max_turns:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        action = bots[seat].choose(view, seat)
        trace.update(json.dumps([seat, action], sort_keys=True).encode())
        if record:
            kind, source, search = search_record(bots[seat].last_capture, view, action, bots[seat].cfg)
            menu = [dict(a) for a in view.actions]
            row = {'schema': SCHEMA, 'game_id': game_id, 'seed': seed, 'rotation': rotation,
                   'decision_index': len(moves), 'seat': seat, 'turn': game.turn, 'phase': game.phase,
                   'legal_actions': menu, 'action': json.loads(json.dumps(action)),
                   'menu_size': len(menu), 'submitted': menu.index(action) if action in menu else None,
                   'obs_sha256': obs_digest(view), 'kind': kind, 'source': source, **search}
            rows.append(row)
            if afterstates is not None:
                afterstates.extend((seed, row['decision_index'], *a)
                                   for a in afterstate_rows(bots[seat].last_capture, row))
        moves.append([seat, json.loads(json.dumps(action)), {}])
        game.apply(seat, action)
    trace.update(json.dumps([game.winner, game.turn]).encode())
    return moves, trace.hexdigest(), rows, game, bots


def trace_sha(seed, *, tiles_dtype='float64', max_turns=1000):
    """The unrecorded served Release 13 trace hash on ``seed`` (scripts/trace_hash.py per-game form)."""
    return play(seed, record=False, tiles_dtype=tiles_dtype, max_turns=max_turns)[1]


# ------------------------------------------------------------------------------------------------ verification
def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def verify_join(replay_path, sidecar_path):
    """Every sidecar row joins exactly one replay decision and vice versa; menus and actions re-derive from the
    replay. Returns the row count; raises on any drift."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.direct_shards import read_action_records, record_moves
    rows = {}
    for row in read_rows(sidecar_path):
        key = (row['game_id'], row['decision_index'], row['seat'])
        if row.get('schema') != SCHEMA or key in rows:
            raise ValueError(f'bad or duplicate sidecar row {key}')
        rows[key] = row
    seen = 0
    for record in read_action_records(replay_path):
        game = Game.new(record['players'], record['seed'])
        game_id = f'{record["seed"]}:r0'
        for i, (seat, action, _flags) in enumerate(record_moves(record)):
            row = rows.get((game_id, i, seat))
            if row is None:
                raise ValueError(f'no sidecar row joins {game_id} decision {i} seat {seat}')
            menu = [dict(a) for a in game.legal_actions(seat)]
            if (seat != game.current or row['legal_actions'] != menu or row['action'] != action
                    or row['menu_size'] != len(menu)
                    or row['submitted'] != (menu.index(action) if action in menu else None)
                    or row['obs_sha256'] != obs_digest(Observation.from_game(game, seat))):
                raise ValueError(f'sidecar row {game_id} decision {i} does not match the replay')
            if row['kind'] == 'forced' and len(menu) != 1:
                raise ValueError(f'{game_id} decision {i}: forced row with {len(menu)} legal actions')
            if row['kind'] != 'searched' and (row['plans'] or row['scores'] or row['chosen'] is not None):
                raise ValueError(f'{game_id} decision {i}: unsearched row carries plans')
            if (row['first_moves'] != [p['first_move'] for p in row['plans']]
                    or row['scores'] != [p['final'] for p in row['plans']]
                    or not all(0 <= m < len(menu) for m in row['first_moves'])):
                raise ValueError(f'{game_id} decision {i}: plan index outside the menu or inconsistent')
            game.apply(seat, action)
            seen += 1
        if (game.winner, game.turn) != (record['winner'], record['turns']):
            raise ValueError(f'{game_id}: replay does not reproduce its outcome')
    if seen != len(rows):
        raise ValueError(f'{len(rows) - seen} sidecar rows join no replay decision')
    return seen


def compare_runs(a, b):
    """Per-game trace identity of two runs on the same seeds, and score deltas over the aligned decisions."""
    ma, mb = (json.loads((Path(p) / 'manifest.json').read_bytes()) for p in (a, b))
    ra, rb = ({(r['game_id'], r['decision_index']): r for r in read_rows(Path(p) / 'sidecar.jsonl')} for p in (a, b))
    games, max_raw, max_final, differ = [], 0.0, 0.0, []
    for ga, gb in zip(ma['games'], mb['games'], strict=True):
        if ga['seed'] != gb['seed']:
            raise ValueError('runs cover different seeds')
        games.append({'seed': ga['seed'], 'a': ga['trace_sha256'], 'b': gb['trace_sha256'],
                      'identical': ga['trace_sha256'] == gb['trace_sha256']})
        gid = f'{ga["seed"]}:r0'
        i = 0
        while (gid, i) in ra and (gid, i) in rb:
            x, y = ra[gid, i], rb[gid, i]
            if x['obs_sha256'] != y['obs_sha256']:
                break  # trajectories diverged before this decision
            if x['action'] != y['action']:
                margins = [_margin(r) for r in (x, y)]
                differ.append({'game_id': gid, 'decision_index': i, 'kind': [x['kind'], y['kind']],
                               'margin_a': margins[0], 'margin_b': margins[1]})
            if x['plans'] and len(x['plans']) == len(y['plans']):
                for p, q in zip(x['plans'], y['plans']):
                    if p['plan'] != q['plan']:
                        continue
                    for key, acc in (('raw', 'raw'), ('final', 'final')):
                        if isinstance(p[key], float) and isinstance(q[key], float):
                            d = abs(p[key] - q[key])
                            if acc == 'raw':
                                max_raw = max(max_raw, d)
                            else:
                                max_final = max(max_final, d)
            i += 1
    return {'games': games, 'identical_games': sum(g['identical'] for g in games),
            'max_abs_raw_t12s_delta': max_raw, 'max_abs_final_score_delta': max_final,
            'differing_aligned_decisions': differ}


def _margin(row):
    """Best minus runner-up final score of a searched row (None if not searched or fewer than two plans)."""
    finals = sorted((x for x in row['scores'] if isinstance(x, float)), reverse=True)
    return finals[0] - finals[1] if len(finals) > 1 else None


# ------------------------------------------------------------------------------------------------ main
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shard_range(cfg, shard=None):
    """(role, start, count) of one run. Without ``shard`` the config declares exactly one split (fixture form).
    With ``shard=(role, index)`` the role's block is tiled from its start into ``cfg['shard_games']``-game shards
    (the last may be shorter); only ``cfg['shard_roles']`` are produced, so a reserve block never is."""
    if shard is None:
        if 'shard_games' in cfg:
            raise ValueError('a sharded config runs only with --shard ROLE INDEX')
        (role, (start, count)), = cfg['split'].items()
        return role, start, count
    role, index = shard
    size = cfg.get('shard_games')
    if (not isinstance(size, int) or isinstance(size, bool) or size < 1 or role not in cfg.get('shard_roles', ())
            or not isinstance(index, int) or isinstance(index, bool)):
        raise ValueError(f'config does not shard role {role!r}')
    start, count = cfg['split'][role]
    offset = index * size
    if not 0 <= offset < count:
        raise ValueError(f'{role} shard {index} is outside its {count}-game block')
    return role, start + offset, min(size, count - offset)


def check_pins(cfg, tiles_dtype, env, afterstates=False):
    """Refuse a run whose policy, dtype, Tiles kernel request or afterstate capture differs from the config's pins."""
    if cfg['policy'] != POLICY or tiles_dtype not in cfg['tiles_dtypes']:
        raise ValueError('config does not declare this policy and dtype')
    if bool(cfg.get('afterstates', False)) != bool(afterstates):
        raise ValueError(f'config pins afterstates={cfg.get("afterstates", False)}; --afterstates disagrees')
    if 'tiles_accel' in cfg and cfg['tiles_accel'] != (env.get('CATAN_TILES_ACCEL') == '1'):
        raise ValueError(f'config pins tiles_accel={cfg["tiles_accel"]}; CATAN_TILES_ACCEL disagrees')


def write_afterstates(path, items):
    """``afterstates.npz`` from (seed, decision, plan, weight, x) items; returns {path, sha256, rows}."""
    import io
    import zipfile
    import numpy as np
    arrays = {'x': np.asarray([i[4] for i in items], np.float16).reshape(len(items), -1),
              'game': np.asarray([i[0] for i in items], np.int64), 'decision': np.asarray([i[1] for i in items], np.int32),
              'plan': np.asarray([i[2] for i in items], np.int16), 'weight': np.asarray([i[3] for i in items], np.float32)}
    if arrays['x'].size and not np.isfinite(arrays['x']).all():
        raise ValueError('non-finite afterstate features after the float16 cast')
    buf = io.BytesIO()  # deterministic npz: sorted keys, fixed zip timestamps, no compression
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        for key in sorted(arrays):
            item = io.BytesIO()
            np.lib.format.write_array(item, np.ascontiguousarray(arrays[key]), allow_pickle=False)
            z.writestr(zipfile.ZipInfo(f'{key}.npy', date_time=(1980, 1, 1, 0, 0, 0)), item.getvalue())
    raw = buf.getvalue()
    Path(path).write_bytes(raw)
    return {'path': Path(path).name, 'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(items),
            'width': int(arrays['x'].shape[1]) if items else 0, 'dtype': 'float16'}


def run(config_path, out, tiles_dtype, shard=None, afterstates=False):
    from catan_ai.engine import BACKEND
    from scripts.direct_shards import _verified_record
    from tools.openhex.arena import source_revision
    started = time.monotonic()
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'{out} exists; a new run needs a new directory')
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required (scripts/cython_run.py)')
    cfg = json.loads(Path(config_path).read_bytes())
    check_pins(cfg, tiles_dtype, os.environ, afterstates)
    kernel = None
    if cfg.get('tiles_accel'):
        from catan_ai.tiles_value import native_accel_binary
        kernel = native_accel_binary()  # verified against the native manifest, Accelerate required
        if kernel is None:
            raise ValueError('tiles_accel pinned but the verified Accelerate kernel is not active')
    split, start, count = shard_range(cfg, shard)
    out.mkdir(parents=True)
    lines, rows, games, identity = [], [], [], None
    kept = [] if afterstates else None
    for seed in range(start, start + count):
        moves, trace, game_rows, game, bots = play(seed, tiles_dtype=tiles_dtype, max_turns=cfg['max_turns'],
                                                   afterstates=kept)
        ids = [bot_identity(b) for b in bots]
        if any(i != ids[0] for i in ids) or (identity is not None and ids[0] != identity):
            raise ValueError(f'seed {seed}: loaded bot identity differs between seats or games')
        identity = ids[0]
        if game.winner is None and cfg.get('fail_on_truncation'):
            raise ValueError(f'seed {seed} truncated at turn {game.turn}; shard aborted, no artifact written')
        if tiles_dtype == 'float32' and set(identity['net_dtypes'].values()) != {'float32'}:
            raise ValueError(f'float32 declared, loaded {identity["net_dtypes"]}')
        lines.append(_verified_record(seed, [f'{POLICY}-{i}' for i in range(4)], game, moves, POLICY, identity))
        rows.extend(game_rows)
        searched = sum(r['kind'] == 'searched' for r in game_rows)
        games.append({'seed': seed, 'game_id': f'{seed}:r0', 'winner': game.winner, 'turns': game.turn,
                      'truncated': game.winner is None, 'decisions': len(moves), 'searched': searched,
                      'trace_sha256': trace})
        print(json.dumps(games[-1]), flush=True)
    replay, sidecar = out / 'replay.actions.jsonl.gz', out / 'sidecar.jsonl'
    with open(replay, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as stream:
        stream.write(''.join(line + '\n' for line in lines).encode())
    sidecar.write_text(''.join(json.dumps(r, sort_keys=True, allow_nan=False) + '\n' for r in rows))
    verify_join(replay, sidecar)
    after = write_afterstates(out / 'afterstates.npz', kept) if afterstates else None
    if source_revision() != revision:
        raise ValueError('source changed during the run')
    manifest = {'schema': SCHEMA, 'config': cfg, 'config_sha256': _sha(config_path), 'revision': revision,
                'backend': BACKEND, 'policy': POLICY, 'bot_identity': identity, 'tiles_dtype': tiles_dtype,
                'tiles_accel': os.environ.get('CATAN_TILES_ACCEL') == '1',
                'tiles_kernel': kernel and {'binary': Path(kernel).name, 'sha256': _sha(kernel)},
                'picker': __import__('catan_ai.hybrid_serving', fromlist=['PICKER']).PICKER,
                'feature_convention': FEATURE_CONVENTION, 'seed_split': {split: [start, count]},
                'shard': None if shard is None else {'role': shard[0], 'index': shard[1],
                                                     'shard_games': cfg['shard_games']},
                'join_key': ['game_id', 'decision_index', 'seat'], 'rotation': 0,
                'replay': {'path': replay.name, 'sha256': _sha(replay), 'format': 'catan-action-record-v2'},
                'sidecar': {'path': sidecar.name, 'sha256': _sha(sidecar), 'rows': len(rows)},
                **({'afterstates': after} if afterstates else {}),
                'games': games, 'truncated': sum(g['truncated'] for g in games),
                'uncertainty_interval': None, 'note': cfg.get('claim', 'fixture: no gameplay-strength claim'),
                'elapsed_s': round(time.monotonic() - started, 1)}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--tiles-dtype', choices=('float32', 'float64'), default='float32',
                        help='t12s/T9/P1 tiles net precision (float32 = new-data default; served is float64)')
    parser.add_argument('--shard', nargs=2, metavar=('ROLE', 'INDEX'),
                        help='one shard of a sharded config (experiments/s0-bulk.json)')
    parser.add_argument('--afterstates', action='store_true',
                        help='also write afterstates.npz (contested plan encoder rows); the config must pin it')
    parser.add_argument('--verify', type=Path, help='check the join of an existing run directory')
    parser.add_argument('--compare', type=Path, nargs=2, help='trace and score parity of two runs')
    args = parser.parse_args(argv)
    if args.verify:
        print(json.dumps({'rows': verify_join(args.verify / 'replay.actions.jsonl.gz', args.verify / 'sidecar.jsonl')}))
    elif args.compare:
        print(json.dumps(compare_runs(*args.compare), indent=1))
    else:
        shard = None if args.shard is None else (args.shard[0], int(args.shard[1]))
        m = run(args.config, args.out, args.tiles_dtype, shard, args.afterstates)
        print(json.dumps({k: m[k] for k in ('replay', 'sidecar', 'truncated', 'elapsed_s')}))


if __name__ == '__main__':
    main()
