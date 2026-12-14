"""Setup-position value rows rebuilt from sealed ``direct_shards`` move records (experiments/p15.json; P15).

P1 (experiments/placement-value.json) trained on setup rows that ``setup_data.py`` made by re-running the served
bot through each record's 8 setup decisions. Every self-play root since T13 stores its full move record beside the
shards (``<split>-NNNN.actions.jsonl.gz``, ``direct_shards.ACTION_RECORD_SCHEMA``), so the same rows come from the
record with no policy decision at all: ``Game.new(players, seed)``, apply the recorded actions, and after every setup
settlement encode the placing seat's view (encoder v2, ``bot._world``) exactly as ``direct_shards._walk`` does at
``point=setup``; label = the record's winner is that seat. This is the consumer the #88 move records were written
for (no corpus replay: ``choose`` is never called). Bit-identity with ``direct_shards.rebuild_rows(record, policy,
'setup', 1, max_turns)`` is a test; this walk only skips the observations after the setup phase, which sample no
row.

The declaration binds the source root's sealed ``DONE.json`` (SHA-256); its split, shard size, max turns, policy and
tiles dtype must equal the source's; every move-record file must match the source's sealed
``shard_actions_sha256``; every rebuilt game's winner and turns must equal both the record and the source sidecar's
outcome, and each sidecar's outcomes must cover exactly the shard's seeds and match the sealed
``shard_outcomes_sha256`` before any game is rebuilt; the loaded bot (only its ``_world`` projection is used) must have the source's sealed value-net, setup-net
and tiles-dtype identity. The economic ``checkpoint_sha256`` is exempt: ``cython_run.py`` binds the parameter model
to the current source tree, so it differs on every tree by construction (both are recorded in DONE.json).
Output shards are ``reencode_v2.write_shard`` shards (the format of the P1 setup roots), one per source shard.

    scripts/cython_run.py -- .venv/bin/python scripts/setup_rows_from_records.py \\
        --config experiments/setup-t13.json --runs runs --output runs/setup-t13-shards --workers 30
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _worker_env import worker_pool  # noqa: E402
from artifact_guard import producer_provenance  # noqa: E402
import direct_shards  # noqa: E402
from reencode_v2 import write_shard  # noqa: E402
from train_value_v2 import file_sha256  # noqa: E402

SETUP_DECISIONS = 8
SETUP_PHASES = ('setup_settlement', 'setup_road')
MATCHED_KEYS = ('split', 'shard_games', 'max_turns')


def source_policy(cfg):
    """The policy a direct_shards declaration played (``selected_policy`` from T14 on, else ``policy``)."""
    return cfg.get('selected_policy') or cfg['policy']


def setup_rows(record, policy, max_turns, tiles_dtype=None):
    """(xs, ys, keys, outcome) of one game's setup rows, rebuilt from its move record with no policy decision."""
    from catan_ai.bots import make_policy
    from catan_ai.encoding import encode
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.tiles_value import resolve_dtype_name, use_tiles_dtype
    seed = record['seed']
    declared = resolve_dtype_name(tiles_dtype) if tiles_dtype is not None else None
    with use_tiles_dtype(declared or 'float64'):
        bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    game = Game.new(record['players'], seed)
    raw_rows = []
    for seat, action, _flags in direct_shards.record_moves(record):
        if game.winner is not None or game.turn >= max_turns:
            raise ValueError(f'seed {seed}: the move record does not end where the game did (actions remain)')
        if game.current != seat:
            raise ValueError(f'seed {seed}: record seat {seat} at a decision of seat {game.current}')
        in_setup = game.phase in SETUP_PHASES
        if in_setup:  # the producer's per-decision observation (kept in setup for identical bot state)
            Observation.for_policy(game, seat, bots[seat])
        game.apply(seat, action)
        if in_setup and action['type'] == 'build_settlement':
            after_view = Observation.for_policy(game, seat, bots[seat])
            raw_rows.append((encode(after_view, bots[seat]._world(after_view)), seat, 0, 0.0, 0.0))
    if game.winner is None and game.turn < max_turns:
        raise ValueError(f'seed {seed}: the move record does not end where the game did (record exhausted)')
    if (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError(f'seed {seed}: the move record does not end where the game did')
    if len(raw_rows) != SETUP_DECISIONS:
        raise ValueError(f'seed {seed}: {len(raw_rows)} setup settlements')
    return direct_shards._labelled(game, raw_rows)


def _job(args):
    line, policy, max_turns, tiles_dtype, sealed = args
    record = json.loads(line)
    xs, ys, keys, outcome = setup_rows(record, policy, max_turns, tiles_dtype)
    if any(sealed.get(k) != outcome[k] for k in ('winner', 'turns', 'truncated')):
        raise ValueError(f'seed {record["seed"]}: rebuilt outcome {outcome} differs from the source sidecar {sealed}')
    sha = hashlib.sha256(line.encode()).hexdigest()
    return record['seed'], xs, ys, keys, sha, outcome['truncated']


def check_source(cfg, runs):
    """The declared source root, its sealed DONE.json, and the policy and dtype that produced it."""
    if len(cfg['roots']) != 1:
        raise ValueError('declare exactly one source root')
    root = cfg['roots'][0]
    src = Path(runs) / root['root']
    done_path = src / 'DONE.json'
    if file_sha256(done_path) != root['done_sha256']:
        raise ValueError(f'{done_path} is not the declared seal')
    done = json.loads(done_path.read_text())
    made = done['config']
    differ = [k for k in MATCHED_KEYS if made.get(k) != cfg.get(k)]
    if differ:
        raise ValueError(f'{root["root"]}: declaration differs from the source on {differ}')
    if source_policy(made) != cfg['policy'] or made.get('tiles_dtype') != cfg.get('tiles_dtype'):
        raise ValueError(f'{root["root"]}: declared policy/tiles_dtype differ from the source')
    if cfg['point'] != 'setup' or cfg['stride'] != 1:
        raise ValueError('setup rows are point "setup", stride 1')
    if not done.get('shard_actions_sha256'):
        raise ValueError(f'{root["root"]}: no sealed move records')
    if not done.get('shard_outcomes_sha256'):
        raise ValueError(f'{root["root"]}: no sealed shard outcomes')
    return src, done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True, help='directory holding the source root')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    src, done = check_source(cfg, args.runs)
    bot_id = direct_shards._bot_identity(cfg['policy'], cfg.get('tiles_dtype'))
    sealed = {k: v for k, v in done.get('bot_identity', {}).items() if k != 'checkpoint_sha256'}
    if any(bot_id.get(k) != v for k, v in sealed.items()):
        raise ValueError(f'loaded bot identity {bot_id} is not the source seal {done["bot_identity"]}')
    args.output.mkdir(parents=True, exist_ok=False)
    prov = producer_provenance()
    started, written, dropped = time.monotonic(), {}, []
    with worker_pool(args.workers) as pool:
        for split, (lo, n) in cfg['split'].items():
            for start in range(0, n, cfg['shard_games']):
                index = start // cfg['shard_games']
                stem = f'{split}-{index:04d}'
                chunk = list(range(lo + start, lo + min(start + cfg['shard_games'], n)))
                side = src / f'{stem}.actions.jsonl.gz'
                if file_sha256(side) != done['shard_actions_sha256'].get(stem):
                    raise ValueError(f'{side} is not the sealed move record')
                sidecar = json.loads((src / f'{stem}.json').read_text())
                outcomes = sidecar.get('outcomes')
                if not isinstance(outcomes, dict) or set(outcomes) != {str(s) for s in chunk}:
                    raise ValueError(f'{stem}: sidecar outcomes do not cover exactly the declared seeds')
                if direct_shards.canonical_sha(outcomes) != done['shard_outcomes_sha256'].get(stem):
                    raise ValueError(f'{stem}: sidecar outcomes are not the sealed shard_outcomes_sha256')
                with gzip.open(side, 'rt') as stream:
                    lines = stream.read().splitlines()
                seeds = [json.loads(line)['seed'] for line in lines]
                if seeds != chunk:
                    raise ValueError(f'{stem}: move records cover seeds {seeds[:1]}..{seeds[-1:]}, declared {chunk[0]}..')
                jobs = [(line, cfg['policy'], cfg['max_turns'], cfg.get('tiles_dtype'), outcomes[str(s)])
                        for line, s in zip(lines, seeds)]
                results = pool.map(_job, jobs, chunksize=16)
                name = write_shard(args.output, split, index, chunk, results)
                meta = json.loads(name.with_suffix('.json').read_text())
                written[name.stem] = meta['npz_sha256']
                dropped += meta['truncated_games']
                print(json.dumps({'split': split, 'shard': name.name, 'rows': meta['rows'],
                                  'seconds': round(time.monotonic() - started)}), flush=True)
    if producer_provenance()['source_files'] != prov['source_files']:
        raise ValueError('source changed while producing; not sealing')
    with (args.output / 'DONE.json').open('x') as stream:
        json.dump({'config': cfg, 'source_done_sha256': cfg['roots'][0]['done_sha256'], 'loaded_bot_identity': bot_id,
                   'source_bot_identity': done.get('bot_identity'),
                   'shards': written, 'truncated_games': dropped, 'seconds': time.monotonic() - started,
                   'provenance': prov}, stream)


if __name__ == '__main__':
    main()
