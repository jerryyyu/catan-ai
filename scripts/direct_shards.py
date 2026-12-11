"""Single-pass direct encoder-v2 shard producer for self-play value data.

Eliminates the 2-pass ``rank_data.py`` -> ``reencode_v2.py`` workflow for pure self-play
value datasets (e.g. T10 ``decision_rate=0``): each seeded game is played once, encoder-v2
rows are extracted directly at the strided target decision point (``roll``, ``end_turn``,
or ``setup``), and ``train_value_v2.shards()``-compatible ``.npz`` shards + sidecars +
``DONE.json`` are written without intermediate per-game JSON files or full-game replays.

Produces bit-for-bit identical ``x``, ``y``, ``game``, ``leaf``, and ``shared`` arrays to
``rank_data.py`` -> ``reencode_v2.py`` (for ``roll``/``end_turn``) and ``setup_data.py``
(for ``setup``) on the same policy, seeds, stride, and engine backend, while verifying the
loaded checkpoint/value-net identity on every worker and game and retaining a hash-bound
per-game outcome inventory (winner, turns, sampled rows, truncation) in every shard sidecar.

Every game's full move record (seat + action + flags, in order) is also written, gzip-compressed, to a per-shard side
file ``<split>-<NNNN>.actions.jsonl.gz`` (one compact JSON line per game, ``ACTION_RECORD_SCHEMA``); its SHA-256 is in
the shard sidecar and DONE.json. Records of schema v2 (T14 on) also carry the policy name, the loaded bot identity
(economic checkpoint, value-net and placement-net npz digests) and, per action, ``{"explore": true}`` when the
policy's seeded end-turn exploration chose it; v1 records (T13) are ``[seat, action]`` pairs and still read. ``Game.new(players, seed)`` plus the recorded actions rebuilds every state with no policy
decision (``rebuild_rows``), so no later consumer needs to replay the policy. Each worker re-applies its record to a
fresh game before returning it, and the shard arrays are unchanged by the record.

Usage:
    scripts/cython_run.py -- .venv/bin/python scripts/direct_shards.py \\
        --config experiments/value-data-t10.json --point end_turn --stride 4 \\
        --shard-games 1000 --output runs/t10-direct-shards --workers 24
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _worker_env import worker_pool  # noqa: E402
from artifact_guard import producer_provenance  # noqa: E402
from rank_data import canonical_sha  # noqa: E402
from train_value_v2 import file_sha256, shard_stats  # noqa: E402

VALID_POINTS = ('roll', 'end_turn', 'setup')
ACTION_RECORD_SCHEMA = 'catan-action-record-v2'
ACTION_RECORD_SCHEMAS = ('catan-action-record-v1', ACTION_RECORD_SCHEMA)  # what read_action_records accepts
ACTION_RECORD_FORMAT = ('gzip (mtime 0) of one compact JSON line per game, in seed order: {"format", "seed", '
                        '"players", "policy", "bot_identity", "winner", "turns", "explored", "actions": [[seat, '
                        'action, flags], ...]}; flags is {} or {"explore": true} (the seeded end-turn exploration '
                        'chose this action: mask it from policy targets). Game.new(players, seed) then '
                        'game.apply(seat, action) for each entry reproduces the game. v1 lines (T13) have no '
                        '"format", "policy", "bot_identity" or "explored" and [seat, action] entries')


def _loaded_bot_identity(bot):
    """Extract the verified checkpoint, value-net, setup-net, and precision identity of a loaded bot."""
    out = {'checkpoint_sha256': getattr(bot, 'model_hash', None)}
    net = getattr(bot, 'net', None)
    meta = getattr(net, 'meta', None)
    if isinstance(meta, dict) and meta.get('npz_sha256'):
        out['value_net_sha256'] = meta['npz_sha256']
    dtype_name = getattr(net, 'dtype_name', None)
    if dtype_name is not None:
        out['tiles_dtype'] = dtype_name
    setup_net = getattr(bot, 'setup_net', None)
    setup_meta = getattr(setup_net, 'meta', None)
    if isinstance(setup_meta, dict) and setup_meta.get('npz_sha256'):
        out['setup_net_sha256'] = setup_meta['npz_sha256']
    return out


def _bot_identity(policy, tiles_dtype=None):
    from catan_ai.bots import make_policy
    from catan_ai.tiles_value import resolve_dtype_name, use_tiles_dtype
    declared = resolve_dtype_name(tiles_dtype) if tiles_dtype is not None else None
    with use_tiles_dtype(declared or 'float64'):
        bot_id = _loaded_bot_identity(make_policy(policy, 0))
    if declared is not None and 'tiles_dtype' in bot_id and bot_id['tiles_dtype'] != declared:
        raise ValueError(f'config declares tiles_dtype={declared!r}, but loaded bot uses {bot_id["tiles_dtype"]!r}')
    return bot_id


def play_direct(args):
    """Play one seeded game once, verifying loaded bot identity and emitting strided rows + outcome."""
    seed, policy, point, stride, max_turns, expected_bot_id, *rest = args
    declared_dtype = rest[0] if rest else None
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.tiles_value import resolve_dtype_name, use_tiles_dtype

    declared = resolve_dtype_name(declared_dtype) if declared_dtype is not None else None
    with use_tiles_dtype(declared or 'float64'):
        bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    actual_bot_id = _loaded_bot_identity(bots[0])
    if declared is not None and 'tiles_dtype' in actual_bot_id and actual_bot_id['tiles_dtype'] != declared:
        raise ValueError(
            f'seed {seed}: config declares tiles_dtype={declared!r}, but worker loaded {actual_bot_id["tiles_dtype"]!r}'
        )
    for i, bot in enumerate(bots):
        bot_id = _loaded_bot_identity(bot)
        if expected_bot_id is not None and bot_id != expected_bot_id:
            raise ValueError(
                f'seed {seed} seat {i}: loaded bot identity {bot_id} differs from declared {expected_bot_id}'
            )
        if bot_id != actual_bot_id:
            raise ValueError(f'seed {seed} seat {i}: loaded bot identity {bot_id} differs from seat 0 {actual_bot_id}')

    players = [f'{policy}-{i}' for i in range(4)]
    game = Game.new(players, seed)

    def decide(seat, view):
        bot = bots[seat]
        before = getattr(bot, 'explored', 0)
        action = bot.choose(view, seat)
        return action, ({'explore': True} if getattr(bot, 'explored', 0) > before else {})

    raw_rows, actions = _walk(game, seed, point, stride, max_turns, bots, decide)
    record = _verified_record(seed, players, game, actions, policy, actual_bot_id)
    xs, ys, keys, outcome = _labelled(game, raw_rows)
    truncated = outcome['truncated']
    tag = f'direct:{policy}:{point}:{stride}:{seed}:{game.winner}:{game.turn}:{canonical_sha(actual_bot_id)}'
    source_sha = hashlib.sha256(tag.encode()).hexdigest()
    return seed, xs, ys, keys, source_sha, truncated, outcome, actual_bot_id, record


def _walk(game, seed, point, stride, max_turns, bots, decide):
    """Drive ``game`` to the end with ``decide(seat, view)``, sampling the strided rows at ``point``.

    Shared by the producer (``decide`` is the policy) and ``rebuild_rows`` (``decide`` reads the record), so both
    select and encode exactly the same positions. ``decide`` returns ``(action, flags)``. Returns the raw rows
    (x, seat, turn, leaf, shared) and the ``[seat, action, flags]`` move list, each action serialized before it is
    applied."""
    from catan_ai.encoding import encode
    from catan_ai.observation import Observation
    offset = seed % stride
    seen = set()
    k = 0
    raw_rows = []  # (x, seat, turn, leaf, shared)
    actions = []

    while game.winner is None and game.turn < max_turns:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        if point == 'roll' and game.phase == 'roll' and (game.turn, seat) not in seen:
            seen.add((game.turn, seat))
            if k % stride == offset:
                world = bots[seat]._world(view)
                raw_rows.append((encode(view, world), seat, game.turn,
                                 bots[seat]._value(world, seat), bots[seat]._score(world, seat)))
            k += 1
        action, flags = decide(seat, view)
        if (point == 'end_turn' and game.phase == 'actions' and action['type'] == 'end_turn'
                and (game.turn, seat) not in seen):
            seen.add((game.turn, seat))
            if k % stride == offset:
                world = bots[seat]._world(view)
                raw_rows.append((encode(view, world), seat, game.turn,
                                 bots[seat]._value(world, seat), bots[seat]._score(world, seat)))
            k += 1
        in_setup = point == 'setup' and game.phase in ('setup_settlement', 'setup_road')
        actions.append([seat, json.loads(json.dumps(action)), flags])
        game.apply(seat, action)
        if in_setup and action['type'] == 'build_settlement':
            if k % stride == offset:
                after_view = Observation.for_policy(game, seat, bots[seat])
                world = bots[seat]._world(after_view)
                raw_rows.append((encode(after_view, world), seat, 0, 0.0, 0.0))
            k += 1
    return raw_rows, actions


def _verified_record(seed, players, game, actions, policy, bot_identity):
    """The game's compact JSON move record, after re-applying it to a fresh ``Game.new`` reproduces the game."""
    from catan_ai.engine import Game
    replay = Game.new(players, seed)
    for seat, action, _flags in actions:
        if replay.current != seat:
            raise ValueError(f'seed {seed}: recorded seat {seat} is not the replay\'s current seat {replay.current}')
        replay.apply(seat, json.loads(json.dumps(action)))
    if (replay.winner, replay.turn) != (game.winner, game.turn):
        raise ValueError(f'seed {seed}: the move record does not reproduce the game')
    return json.dumps({'format': ACTION_RECORD_SCHEMA, 'seed': seed, 'players': players, 'policy': policy,
                       'bot_identity': bot_identity, 'winner': game.winner, 'turns': game.turn,
                       'explored': sum(1 for *_, flags in actions if flags.get('explore')),
                       'actions': actions}, separators=(',', ':'))


def read_action_records(path):
    """Every game record of one ``*.actions.jsonl.gz`` side file, in seed order (v1 and v2 lines, as stored)."""
    with gzip.open(path, 'rt') as stream:
        records = [json.loads(line) for line in stream]
    for record in records:
        if record.get('format', ACTION_RECORD_SCHEMAS[0]) not in ACTION_RECORD_SCHEMAS:
            raise ValueError(f'{Path(path).name} seed {record.get("seed")}: unknown record format {record["format"]!r}')
    return records


def record_moves(record):
    """``(seat, action, flags)`` for every recorded action; a v1 (T13) entry has no flags, given as ``None``
    (exploration unknown), a v2 entry ``{}`` or ``{"explore": true}``."""
    for entry in record['actions']:
        if len(entry) == 2:
            yield entry[0], entry[1], None
        else:
            seat, action, flags = entry
            yield seat, action, flags


def rebuild_rows(record, policy, point, stride, max_turns, tiles_dtype=None):
    """Rebuild one game's shard rows from its move record without any policy decision.

    The bots are loaded only for the encoder's world projection and the ``leaf``/``shared`` value readouts;
    ``choose`` is never called. Returns (xs, ys, keys, outcome) as the producer computed them."""
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.tiles_value import resolve_dtype_name, use_tiles_dtype
    seed = record['seed']
    declared = resolve_dtype_name(tiles_dtype) if tiles_dtype is not None else None
    with use_tiles_dtype(declared or 'float64'):
        bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    moves = record_moves(record)

    def decide(seat, view):
        recorded_seat, action, flags = next(moves, (None, None, None))
        if action is None:
            raise ValueError(f'seed {seed}: the move record does not end where the game did (record exhausted)')
        if recorded_seat != seat:
            raise ValueError(f'seed {seed}: record seat {recorded_seat} at a decision of seat {seat}')
        return action, flags or {}

    game = Game.new(record['players'], seed)
    raw_rows, _ = _walk(game, seed, point, stride, max_turns, bots, decide)
    if next(moves, None) is not None or (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError(f'seed {seed}: the move record does not end where the game did')
    return _labelled(game, raw_rows)


def _labelled(game, raw_rows):
    """(xs, ys, keys, outcome) of a finished game; a truncated game keeps its outcome but contributes no rows."""
    truncated = game.winner is None
    xs = [] if truncated else [r[0] for r in raw_rows]
    ys = [] if truncated else [int(game.winner == r[1]) for r in raw_rows]
    keys = [] if truncated else [(r[2], r[1], r[3], r[4]) for r in raw_rows]
    outcome = {'winner': game.winner, 'turns': game.turn, 'rows': len(xs), 'truncated': truncated}
    return xs, ys, keys, outcome


def write_direct_shard(output, split, index, chunk, results, expected_bot_id):
    """Verify every game's loaded bot identity and write one NPZ shard + hash-bound sidecar."""
    for seed, _, _, _, _, _, _, loaded_id, _ in results:
        if loaded_id != expected_bot_id:
            raise ValueError(
                f'seed {seed}: worker bot identity {loaded_id} differs from declared {expected_bot_id}'
            )
    xs = [x for _, gx, *_ in results for x in gx]
    ys = [y for _, _, gy, *_ in results for y in gy]
    games = [s for s, gx, *_ in results for _ in gx]
    ks = [k for _, _, _, gk, *_ in results for k in gk]
    arrays = {
        'x': np.asarray(xs, dtype=np.float16),
        'y': np.asarray(ys, dtype=np.uint8),
        'game': np.asarray(games, dtype=np.int32),
        'leaf': np.asarray([k[2] for k in ks], dtype=np.float32),
        'shared': np.asarray([k[3] for k in ks], dtype=np.float32),
    }
    name = Path(output) / f'{split}-{index:04d}.npz'
    with name.open('xb') as stream:
        np.savez(stream, **arrays)
    outcomes = {str(r[0]): r[6] for r in results}
    outcomes_sha = canonical_sha(outcomes)
    sidecar = {
        'split': split,
        'seeds': [chunk[0], chunk[-1]],
        **shard_stats(arrays),
        'npz_sha256': file_sha256(name),
        'source_sha256': {str(r[0]): r[4] for r in results},
        'truncated_games': sorted(r[0] for r in results if r[5]),
        'outcomes': outcomes,
        'outcomes_sha256': outcomes_sha,
        'bot_identity': expected_bot_id,
    }
    actions_name = Path(output) / f'{split}-{index:04d}.actions.jsonl.gz'
    with actions_name.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as stream:
        for r in results:
            stream.write(r[8].encode() + b'\n')
    sidecar['actions_file'] = actions_name.name
    sidecar['actions_sha256'] = file_sha256(actions_name)
    sidecar['action_record_schema'] = ACTION_RECORD_SCHEMA
    with name.with_suffix('.json').open('x') as stream:
        json.dump(sidecar, stream)
    return name, sidecar


def build_effective_config(raw_cfg, *, point=None, stride=None, shard_games=None):
    """Resolve effective shard declaration from config + optional CLI overrides.

    A declaration with ``selected_policy`` (T14 on) plays that policy, which must be one of its ``policy_options``;
    it refuses while ``selected_policy`` is null (the launch commit sets it, citing the selection receipt) and
    unless its ``status`` is ``ready`` (the owner's go)."""
    cfg = dict(raw_cfg)
    if 'selected_policy' in cfg:
        selected, options = cfg['selected_policy'], cfg.get('policy_options') or {}
        if selected is None:
            raise ValueError(f'{cfg.get("name")}: selected_policy is null; the launch commit sets it by the declared '
                             'selection_rule, citing the receipt, before any game')
        if selected not in options.values():
            raise ValueError(f'{cfg.get("name")}: selected_policy {selected!r} is not one of {sorted(options.values())}')
        if cfg.get('policy', selected) != selected:
            raise ValueError(f'{cfg.get("name")}: policy {cfg["policy"]!r} differs from selected_policy {selected!r}')
        if cfg.get('status') != 'ready':
            raise ValueError(f'{cfg.get("name")}: status is {cfg.get("status")!r}, not \'ready\'; no game may be '
                             'produced under this declaration yet')
        cfg['policy'] = selected
    if point is not None:
        cfg['point'] = point
    if stride is not None:
        cfg['stride'] = stride
    if shard_games is not None:
        cfg['shard_games'] = shard_games
    if cfg.get('point') not in VALID_POINTS:
        raise ValueError(f"point must be one of {VALID_POINTS}, got {cfg.get('point')!r}")
    cfg.setdefault('stride', 1 if cfg['point'] == 'setup' else 4)
    if not isinstance(cfg['stride'], int) or cfg['stride'] < 1:
        raise ValueError(f"stride must be a positive integer, got {cfg['stride']!r}")
    cfg.setdefault('shard_games', 1000)
    if not isinstance(cfg['shard_games'], int) or cfg['shard_games'] < 1:
        raise ValueError(f"shard_games must be a positive integer, got {cfg['shard_games']!r}")
    if 'policy' not in cfg or 'max_turns' not in cfg or 'split' not in cfg:
        raise ValueError('config must declare policy, max_turns, and split')
    if 'tiles_dtype' in cfg and cfg['tiles_dtype'] is not None:
        from catan_ai.tiles_value import resolve_dtype_name
        cfg['tiles_dtype'] = resolve_dtype_name(cfg['tiles_dtype'])
    blocks = [set(range(lo, lo + n)) for lo, n in cfg['split'].values()]
    if any(a & b for i, a in enumerate(blocks) for b in blocks[i + 1:]):
        raise ValueError('declared splits overlap')
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--point', choices=VALID_POINTS, default=None,
                        help='override config point (roll, end_turn, or setup)')
    parser.add_argument('--stride', type=int, default=None, help='override config row stride')
    parser.add_argument('--shard-games', type=int, default=None, help='override config shard_games')
    parser.add_argument('--expect-checkpoint-sha256', default=None,
                        help='refuse unless the loaded economic checkpoint has this sha256 (recorded in provenance)')
    args = parser.parse_args(argv)

    raw_cfg = json.loads(args.config.read_text())
    cfg = build_effective_config(raw_cfg, point=args.point, stride=args.stride, shard_games=args.shard_games)
    declared_dtype = cfg.get('tiles_dtype')
    expected_bot_id = _bot_identity(cfg['policy'], declared_dtype)
    if args.expect_checkpoint_sha256 is not None and \
            expected_bot_id.get('checkpoint_sha256') != args.expect_checkpoint_sha256:
        raise ValueError(f'loaded economic checkpoint {expected_bot_id.get("checkpoint_sha256")} is not the asserted '
                         f'{args.expect_checkpoint_sha256}')
    args.output.mkdir(parents=True, exist_ok=False)
    started_provenance = producer_provenance()
    if args.expect_checkpoint_sha256 is not None:
        started_provenance['asserted_checkpoint_sha256'] = args.expect_checkpoint_sha256

    started, written, shard_outcomes, shard_actions, truncated = time.monotonic(), {}, {}, {}, []
    with worker_pool(args.workers) as pool:
        for split, (lo, n) in cfg['split'].items():
            seeds = list(range(lo, lo + n))
            for shard_start in range(0, n, cfg['shard_games']):
                chunk = seeds[shard_start:shard_start + cfg['shard_games']]
                jobs = [(s, cfg['policy'], cfg['point'], cfg['stride'], cfg['max_turns'],
                         expected_bot_id, declared_dtype)
                        for s in chunk]
                results = pool.map(play_direct, jobs, chunksize=4)
                name, sidecar = write_direct_shard(
                    args.output, split, shard_start // cfg['shard_games'], chunk, results, expected_bot_id
                )
                written[name.stem] = sidecar['npz_sha256']
                shard_outcomes[name.stem] = sidecar['outcomes_sha256']
                shard_actions[name.stem] = sidecar['actions_sha256']
                truncated += sidecar['truncated_games']
                print(json.dumps({'split': split, 'shard': name.name, 'rows': sidecar['rows'],
                                  'seconds': round(time.monotonic() - started)}), flush=True)

    if producer_provenance()['source_files'] != started_provenance['source_files']:
        raise ValueError('source changed while producing; not sealing this shard set')
    if _bot_identity(cfg['policy'], declared_dtype) != expected_bot_id:
        raise ValueError('bot checkpoint identity changed while producing; not sealing this shard set')
    with (args.output / 'DONE.json').open('x') as stream:
        json.dump({'config': cfg, 'config_sha256': canonical_sha(cfg), **expected_bot_id,
                   'bot_identity': expected_bot_id, 'shards': written,
                   'shard_outcomes_sha256': shard_outcomes, 'truncated_games': truncated,
                   'shard_actions_sha256': shard_actions,
                   'action_record': {'schema': ACTION_RECORD_SCHEMA, 'format': ACTION_RECORD_FORMAT},
                   'seconds': time.monotonic() - started, 'provenance': started_provenance}, stream)


if __name__ == '__main__':
    main()
