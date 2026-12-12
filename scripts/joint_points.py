"""Recover terminal scoring sources on a fixed random sample of #208 DEV traces."""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import mean, stdev
import time

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_field import healthy
from scripts.joint_greedy import SPEC, OPPONENT, check_external
from scripts.openhex_build import verify
from tools.openhex import catanrl
from tools.openhex.arena import admit, play_game, source_revision

PATH = Path('runs/greedy1/hybrid.json')
PLAN = dict(sample_seed=172241, boards=32, rotations=4,
            parent='aa00f0a00f310d4eef5bdce1725bb8652e57657c',
            receipt='bbd46d720ef8086b2e996560c7db4be4a827dea0c0a6ab6cfa91e62b6fe15cfc',
            gate='All sampled games healthy with identical traces and reconciled terminal scores. '
                 'Descriptive only. No new strength or latency evidence.')


def points(state, color):
    # Count a city as a site plus one upgrade. No information goes back to any seat.
    cities = state.board.player_city_count(color)
    total = state.compute_vp(color)
    result = dict(sites=state.board.player_settlement_count(color)+cities, upgrades=cities,
                  cards=total-state.compute_public_vp(color),
                  road=2*int(state.longest_road_player == color),
                  army=2*int(state.largest_army_player == color))
    if sum(result.values()) != total or min(result.values()) < 0 or result['sites'] < 2:
        raise ValueError('invalid terminal points')
    return result


def verify_game(row, old, scores):
    keys = ('seed', 'rotation', 'turn_order', 'seats', 'candidate_position', 'winner_position',
            'candidate_won', 'vp', 'actions', 'turns', 'action_trace_sha256', 'candidate_builds_and_trades')
    if not healthy(row) or not healthy(old) or any(row[k] != old[k] for k in keys):
        raise ValueError('trace mismatch')
    peers = {str(i) for i in range(4) if i != row['rotation']}
    for g in (row, old):
        if set(g['plugin_diagnostics']) != peers or any(
                d[k] for d in g['plugin_diagnostics'].values()
                for k in ('errors', 'native_fallbacks', 'replay_mismatches')):
            raise ValueError('external error')
    if (len(scores) != 4 or [sum(s.values()) for s in scores] != row['vp']
            or scores[row['rotation']]['sites'] != 2+row['candidate_builds_and_trades']['settlements']):
        raise ValueError('score mismatch')


def reference():
    cfg = json.loads(SPEC.read_bytes())
    if sha256(PATH) != PLAN['receipt']:
        raise ValueError('changed source')
    receipt = json.loads(PATH.read_bytes())
    admission = json.loads(json.dumps(admit(cfg)))
    if (receipt['source'] != dict(head=PLAN['parent'], dirty=False)
            or receipt['config'] != cfg or receipt['config_sha256'] != sha256(SPEC)
            or receipt['matchup'] != cfg['matchups'][0] or receipt['engine_backend'] != 'cython'
            or receipt['openhex'] != verify() or receipt['admission'] != admission
            or receipt['catanrl'] != {OPPONENT: catanrl.probe('openhex-v2')}):
        raise ValueError('changed replay identity')
    latency = check_external(receipt, cfg, admission)
    start, count = cfg['seeds']
    rows = receipt['per_game']
    index = {(g['seed'], g['rotation']): g for g in rows}
    if len(rows) != count*4 or set(index) != {(s,i) for s in range(start,start+count) for i in range(4)}:
        raise ValueError('invalid board grid')
    return cfg, index, latency


def summarize(games):
    grid = {(g['seed'], g['rotation']): g['scores'] for g in games}
    seeds = sorted({s for s, _ in grid})
    if len(grid) != len(games) or len(grid) != 4*len(seeds) or len(seeds) < 2:
        raise ValueError('incomplete rotations')
    result = {}
    for key in ('sites','upgrades','cards','road','army','total'):
        def value(s, i, j, key=key):
            p = grid[s,i][j]
            return sum(p.values()) if key == 'total' else p[key]
        ours = [mean(value(s,i,i) for i in range(4)) for s in seeds]
        peers = [mean(value(s,i,j) for i in range(4) for j in range(4) if i != j) for s in seeds]
        delta = [a-b for a,b in zip(ours,peers,strict=True)]
        margin = 1.96*stdev(delta)/len(delta)**.5
        result[key] = dict(hybrid=mean(ours), greedy=mean(peers), delta=mean(delta),
                           board_normal_ci95=[mean(delta)-margin, mean(delta)+margin])
    return result


def run(out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython' or os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('requires clean Cython and PYTHONHASHSEED=0')
    cfg, index, latency = reference()
    matchup = cfg['matchups'][0]
    specs = [matchup['candidate'], *matchup['opponents']]
    seeds = sorted(random.Random(PLAN['sample_seed']).sample(sorted({s for s,_ in index}), PLAN['boards']))
    games = []
    for seed in seeds:
        for i in range(PLAN['rotations']):
            scores = []

            def capture(table, scores=scores):
                scores.extend(points(table.state,c) for c in table.state.turn_order)

            row, _ = play_game(seed, i, specs, cfg['max_actions'], capture_replay=capture)
            verify_game(row,index[seed,i],scores)
            games.append(dict(seed=seed, rotation=i, scores=scores, winner=row['winner_position'],
                              vp=row['vp'], trace=row['action_trace_sha256'], seconds=row['seconds']))
            print(seed, i, len(games), flush=True)
    if source_revision() != rev or reference()[2] != latency:
        raise ValueError('changed inputs')
    report = dict(plan=PLAN, source=rev, backend=BACKEND, config=cfg, parent_external_latency_pass=latency,
                  games=games, summary=summarize(games), truncated=0, elapsed_s=time.monotonic()-start)
    publish(out, lambda p: p.write_text(json.dumps(report,allow_nan=False)))
    print(report['summary'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    run(parser.parse_args().out)
