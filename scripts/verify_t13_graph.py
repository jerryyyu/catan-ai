"""Reproduce the sealed T13 offline, latency and optional OpenHex decisions."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench_t13_planner import CONTROL, summarize
from gate_t13_graph import coverage, intervals, pick
from screen_t13_graph import ARMS, PREFIX, bind_screen, read, selection, strength_verdict, verify_offline_inventory
from train_value_v2 import file_sha256


def same(actual, expected, description):
    if actual != expected:
        raise ValueError(f'{description} differs from its sealed receipt')


def verify(args):
    declaration = read(args.declaration)
    digest = file_sha256(args.declaration)
    offline = read(args.offline / 'DONE.json')
    latency = read(args.latency)
    models = {arm: pick(getattr(args, arm), arm, declaration, digest)[0] for arm in ARMS}
    expected = {arm: row['checkpoint_sha256'] for arm, row in models.items()}
    same(offline['declaration_sha256'], digest, 'offline declaration')
    same(latency['declaration_sha256'], digest, 'latency declaration')
    same(offline['arms'], expected, 'offline checkpoints')
    same(latency['models'], expected, 'latency checkpoints')
    same(offline['reference'], declaration['reference'], 'T12 reference')
    verify_offline_inventory(args.offline, declaration, offline)

    values, actions, references = [], [], []
    for name in sorted(offline['shards']):
        with np.load(args.offline / name, allow_pickle=False) as shard:
            values.append(shard['value_rows'])
            actions.append(shard['policy_rows'])
            references.append(shard['t12'])
    values, actions, references = map(np.concatenate, (values, actions, references))
    first, games = declaration['test']
    held_out = list(range(first, first + games))
    same(np.unique(values[:, 0]).tolist(), held_out, 'held-out value game inventory')
    same(np.unique(actions[:, 0]).tolist(), held_out, 'held-out policy game inventory')
    same(len(values), offline['value_rows'], 'value row count')
    same(coverage(actions), offline['coverage'], 'policy coverage')
    same(intervals(values, actions, references, declaration), offline['offline'], 'offline metrics')
    same(set(latency['samples']), {CONTROL, *ARMS}, 'latency sample inventory')
    for arm, rows in latency['samples'].items():
        same(summarize(rows, latency['summary'][arm]['work']), latency['summary'][arm], f'{arm} latency')
    selected = selection(declaration, offline, latency)
    result = {'offline': offline['offline'], 'coverage': offline['coverage'], 'latency': latency['summary'],
              'selected_arm': selected, 'strength': 'pending' if selected else 'NO_OFFLINE_PASS'}

    if args.screen is not None:
        if args.screen_declaration is None:
            raise ValueError('a screen requires its frozen --screen-declaration')
        template = read(args.screen_declaration)
        screen = read(args.screen / 'verdict.json')
        selection_record = {'arm': selected, 'screen_declaration_sha256': file_sha256(args.screen_declaration),
                            'offline_sha256': file_sha256(args.offline / 'DONE.json'),
                            'latency_sha256': file_sha256(args.latency)}
        if selected is None:
            same(screen, {**selection_record, 'verdict': 'NO_OFFLINE_PASS'}, 'no-pass verdict')
        else:
            bound = read(args.screen / 'config.json')
            candidate = 'ours:' + PREFIX + selected
            same(bound, bind_screen(template, selection_record, expected[selected]), 'bound screen declaration')
            receipts = {}
            for name in ('unified-t13', 'p1-et'):
                path = args.screen / f'{name}.json'
                same(file_sha256(path), screen['receipt_sha256'][name], f'{name} matchup digest')
                receipt = read(path)
                same(receipt['config_sha256'], file_sha256(args.screen / 'config.json'), f'{name} config')
                admitted = receipt['admission']['policies'][candidate]['unified_t13']
                same(admitted['sha256'], expected[selected], f'{name} admitted checkpoint')
                same(admitted['arm'], selected, f'{name} admitted arm')
                same(admitted['declaration_sha256'], digest, f'{name} admitted declaration')
                receipts[name] = receipt
            calculated = strength_verdict(bound, receipts)
            same(calculated, {key: value for key, value in screen.items() if key != 'receipt_sha256'},
                 'strength verdict')
        result['strength'] = screen['verdict']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('flat', 'graph', 'offline', 'latency', 'declaration'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    parser.add_argument('--screen', type=Path)
    parser.add_argument('--screen-declaration', type=Path)
    print(json.dumps(verify(parser.parse_args()), indent=2))


if __name__ == '__main__':
    main()
