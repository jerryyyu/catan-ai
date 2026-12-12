"""Verify published CatanRL shards and the corpus index without changing either."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.artifact_guard import sha256  # noqa: E402
from scripts.openhex_catanrl_corpus import seal, verify_shard  # noqa: E402

SHARD_FILE = re.compile(r'shard-(\d{5})\.(receipt\.json|jsonl\.gz)$')


def inventory(root):
    files = {'receipt.json': set(), 'jsonl.gz': set()}
    for child in root.iterdir():
        match = SHARD_FILE.fullmatch(child.name)
        if match:
            files[match[2]].add(int(match[1]))
    return files['receipt.json'], files['jsonl.gz']


def audit(config_path, shards, corpus, expected_head):
    cfg = json.loads(config_path.read_bytes())
    cfg_sha = sha256(config_path)
    receipts, data = inventory(shards)
    # Snapshot receipts first so a writer publishing the next one is harmless.
    if receipts != set(range(len(receipts))):
        raise ValueError('published receipts are not a contiguous prefix')
    if receipts - data:
        raise ValueError('a published receipt is missing its replay data')
    report = {'config_sha256': cfg_sha, 'sealed_shards': len(receipts),
              'data_without_receipt': sorted(data - receipts), 'attempts': 0,
              'completed': 0, 'truncations': 0, 'rejected_actions': 0, 'replay_bytes': 0,
              'generation_seconds': 0., 'identity': None, 'crashes': Counter(),
              'wins_by_seat': [0] * 4, 'completed_with_fallback': 0,
              'completed_missing_fallback_provenance': 0, 'fallback_actions_in_completed': 0}
    done_path = corpus / 'DONE.json'
    index_path = corpus / 'games.jsonl'
    done_bytes = done_path.read_bytes() if done_path.exists() else None
    done = json.loads(done_bytes) if done_bytes is not None else None
    expected = {'train': [0, cfg['selection']['train_completed_games']],
                'test': [cfg['selection']['train_completed_games'], cfg['selection']['held_out_completed_games']]}
    if done is not None:
        if (done['kind'] != 'openhex-catanrl-corpus-v1' or done['config'] != cfg
                or done['config_sha256'] != cfg_sha or done['split'] != expected
                or done['selected'] != cfg['completed_games_target']
                or len(done['shards']) != len(receipts) or sha256(index_path) != done['index_sha256']):
            raise ValueError('published corpus manifest does not match its declaration or index')
    report['corpus_state'] = 'sealed' if done is not None else (
        'index_without_done' if index_path.exists() else 'not_sealed')
    index = index_path.open('rb') if done is not None else None
    try:
        selected = 0
        for shard in sorted(receipts):
            receipt, games, digest = verify_shard(shards, shard, cfg, cfg_sha)
            identity = {k: receipt[k] for k in ('source', 'comparator', 'openhex', 'engine_backend')}
            if receipt['source']['head'] != expected_head or (
                    report['identity'] is not None and report['identity'] != identity):
                raise ValueError(f'shard {shard}: wrong or mixed producer')
            report['identity'] = identity
            report['attempts'] += len(receipt['games'])
            report['completed'] += len(games)
            report['truncations'] += receipt['truncated_games']
            report['rejected_actions'] += sum(sum(game['rejected']) for game in receipt['games'])
            report['generation_seconds'] += receipt.get('elapsed_s', 0.)
            report['replay_bytes'] += (shards / f'shard-{shard:05d}.jsonl.gz').stat().st_size
            report['crashes'].update(game['crash'] for game in receipt['games'] if game['crash'])
            for row in receipt['games']:
                if not row['exported']:
                    continue
                report['wins_by_seat'][row['winner_position']] += 1
                if 'native_fallbacks' not in row:
                    report['completed_missing_fallback_provenance'] += 1
                else:
                    count = row['native_fallbacks']
                    if type(count) is not int or count < 0:
                        raise ValueError(f'seed {row["seed"]}: invalid native fallback count')
                    report['completed_with_fallback'] += int(count > 0)
                    report['fallback_actions_in_completed'] += count
            if index is None:
                continue
            expected_shard = {'shard': shard, 'completed': len(games), 'attempts': len(receipt['games']),
                              'receipt_sha256': digest, 'data_sha256': receipt['data_sha256']}
            if done['shards'][shard] != expected_shard:
                raise ValueError(f'shard {shard}: inventory differs from the corpus manifest')
            for game in games[:done['selected'] - selected]:
                split = 'train' if selected < expected['test'][0] else 'test'
                if json.loads(index.readline()) != dict(game, index=selected, split=split):
                    raise ValueError(f'corpus row {selected}: wrong replay or split')
                selected += 1
        if index is not None:
            if (index.readline() or selected != done['selected'] or report['attempts'] != done['attempts']
                    or report['completed'] != done['completed'] or report['identity'] != done['identity']
                    or report['rejected_actions'] != done['rejected_actions']
                    or report['rejected_actions'] > cfg['qualification']['max_rejected_actions']
                    or report['completed'] / report['attempts'] < cfg['qualification']['minimum_completed_fraction']
                    or done_path.read_bytes() != done_bytes or sha256(index_path) != done['index_sha256']):
                raise ValueError('published corpus totals or quality bar do not match its records')
            report['selected'] = selected
            report['split'] = expected
    finally:
        if index is not None:
            index.close()
    return report


def stage_index_recovery(config, shards, corpus, expected_head, staging):
    before = audit(config, shards, corpus, expected_head)
    if before['corpus_state'] != 'index_without_done' or before['data_without_receipt']:
        raise ValueError('expected a published index with no DONE and fully sealed replay shards')
    staged_manifest = seal(shards, config, staging)
    if staged_manifest['index_sha256'] != sha256(corpus / 'games.jsonl'):
        raise ValueError('recomputed index differs from the original; the original was preserved')
    return audit(config, shards, staging, expected_head)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('config', 'shards', 'corpus'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    parser.add_argument('--expected-head', required=True)
    parser.add_argument('--stage-index-recovery', type=Path, help='re-seal into a separate directory')
    args = parser.parse_args()
    if args.stage_index_recovery is None:
        result = audit(args.config, args.shards, args.corpus, args.expected_head)
    else:
        result = stage_index_recovery(args.config, args.shards, args.corpus,
                                      args.expected_head, args.stage_index_recovery)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
