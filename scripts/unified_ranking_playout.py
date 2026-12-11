"""Compare T9 and readout decisions against shared-seed counterfactual outcomes."""

import argparse
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import statistics
from time import monotonic

import torch

from artifact_guard import producer_provenance
from catan_ai.bots import make_policy
from pv2_data import playout
from reencode_v2 import replay
from catan_ai.unified_readout import UnifiedReadout, best_plan, candidate_batch, history_ids, predict
from unified_replay import POLICY, ROOT_IDENTITY, write_json


def rank_decisions(seed, config, source, hashes, teacher, model):
    path = source / 'games' / f'{seed}.json'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != hashes[str(seed)]:
        raise ValueError(f'{seed}: source does not match sealed shard')
    width = config['candidate_build_plans']
    if teacher.K != width:
        raise ValueError('T9 and the readout must score the same candidate width')
    sampled, eligible, previous_turn = [], 0, None
    rng = random.Random(seed * 17 + config['seed'])

    def capture(game, view, bot, chosen):
        nonlocal eligible, previous_turn
        key = (view.turn, view.seat)
        if view.phase != 'actions' or key == previous_turn or not any(a['type'] == 'end_turn' for a in view.actions):
            return
        previous_turn = key
        root, rows, options = candidate_batch(teacher, view, view.seat, width)
        if len(options) < 2:
            return
        eligible += 1
        limit = config['decisions_per_game']
        slot = eligible - 1 if eligible <= limit else rng.randrange(eligible)
        if slot >= limit:
            return
        reference = teacher._pick(view, view.seat)
        candidates = [seq for seq, _ in options]
        if reference not in candidates:
            raise ValueError('T9 reference picked outside the replayed candidate list')
        readout = best_plan(options, predict(model, root, history_ids(view.events, view.seat), rows))
        item = (deepcopy(game, {id(game.board): game.board}), view.seat, candidates, reference, readout)
        if slot == len(sampled):
            sampled.append(item)
        else:
            sampled[slot] = item

    _, _, _, _, replay_digest, truncated = replay(
        (seed, path, ROOT_IDENTITY, 'end_turn', 3, config['max_turns'], POLICY), on_decision=capture,
    )
    if replay_digest != digest:
        raise ValueError(f'{seed}: source changed during replay')
    decisions = []
    for game, seat, candidates, teacher_pick, readout_pick in ([] if truncated else sampled):
        bots = [make_policy(config['continuation'], seed * 17 + s + 1) for s in range(4)]
        streams = [seed * 1_000_003 + game.turn * 101 + r for r in range(config['playouts'])]
        control = [playout(game, bots, seat, teacher_pick, stream, config['max_turns']) for stream in streams]
        candidate = (control if teacher_pick == readout_pick else
                     [playout(game, bots, seat, readout_pick, stream, config['max_turns']) for stream in streams])
        decisions.append({'turn': game.turn, 'seat': seat, 'candidates': candidates,
                          'teacher_pick': teacher_pick, 'readout_pick': readout_pick,
                          'streams': streams, 'teacher': control, 'readout': candidate})
    return {'seed': seed, 'source_sha256': digest, 'replay_truncated': truncated, 'decisions': decisions}


def summarize(games, config):
    complete = len(games) == config['games'] and all(
        not game['replay_truncated'] and len(game['decisions']) == config['decisions_per_game'] for game in games
    )
    invalid = {'illegal': 0, 'truncated': 0}
    clusters = []
    for game in games:
        differences = []
        for d in game['decisions']:
            for control, candidate in zip(d['teacher'], d['readout'], strict=True):
                for result in (control, candidate):
                    if result in invalid:
                        invalid[result] += 1
                differences.append(int(candidate == 'win') - int(control == 'win'))
        if differences:
            clusters.append(statistics.mean(differences))
    if not complete or any(invalid.values()):
        return {'complete': complete, **invalid, 'lift': None, 'ci95': None}
    rng = random.Random(config['seed'])
    bootstrap = sorted(statistics.mean(rng.choices(clusters, k=len(clusters))) for _ in range(5000))
    return {'complete': complete, **invalid, 'lift': statistics.mean(clusters),
            'ci95': [bootstrap[125], bootstrap[4874]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'source', 'witness', 'artifact', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    started = monotonic()
    proof_raw = args.witness.read_bytes()
    proof = json.loads(proof_raw)
    seeds = range(cfg['first_seed'], cfg['first_seed'] + cfg['games'])
    receipt = json.loads((args.artifact / 'DONE.json').read_text())
    seen = {g['seed'] for key in ('fit_games', 'test_games') for g in receipt[key]}
    if proof['split'] != 'train' or seen.intersection(seeds):
        raise ValueError('diagnostic replays must be disjoint from the readout fit and validation')
    raw = (args.artifact / 'readout.pt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt['weights_sha256']:
        raise ValueError('readout checkpoint does not match its receipt')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    model = UnifiedReadout()
    model.load_state_dict(torch.load(BytesIO(raw), map_location='cpu', weights_only=True))
    model.eval()
    teacher = make_policy('planner_pv2_tiles_va_t9', cfg['seed'])
    teacher.K = cfg['candidate_build_plans']
    if teacher.net.meta['npz_sha256'] != receipt['teacher_npz_sha256']:
        raise ValueError('T9 checkpoint differs from distillation teacher')
    args.output.mkdir(exist_ok=False, parents=True)
    provenance = producer_provenance()
    games = []
    for seed in seeds:
        if monotonic() - started > cfg['compute_budget_seconds']:
            break
        game = rank_decisions(seed, cfg, args.source, proof['source_sha256'], teacher, model)
        write_json(args.output / f'{seed}.json', game)
        games.append(game)
        print(f'{seed}: {len(game["decisions"])} replayed candidate comparisons', flush=True)
    result = summarize(games, cfg)
    write_json(args.output / 'DONE.json', {'config': cfg, 'provenance': provenance,
               'weights_sha256': receipt['weights_sha256'], 'teacher_sha256': receipt['teacher_npz_sha256'],
               'witness_sha256': hashlib.sha256(proof_raw).hexdigest(), 'seconds': monotonic() - started,
               'games': games, 'result': result})
    print(json.dumps(result))


if __name__ == '__main__':
    main()
