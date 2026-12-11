"""Export pre-action opening masks and selected actions from a sealed CatanRL corpus."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import file_digest, sha256
from itertools import islice
import json
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from catan_ai.engine import BACKEND  # noqa: E402
from scripts._worker_env import single_thread_blas  # noqa: E402
from scripts.artifact_guard import publish  # noqa: E402
from scripts.openhex_build import verify  # noqa: E402
from scripts.openhex_catanrl_corpus import corpus_usage  # noqa: E402
from scripts.openhex_catanrl_value_rows import jobs  # noqa: E402
from scripts.openhex_clone_data import chosen_engine  # noqa: E402
from scripts.openhex_replay_rows import (  # noqa: E402
    FoldError, ScriptedRng, action_for, reference, seat_view, static_board,
)
from tools.openhex.arena import resolve_workers, source_revision  # noqa: E402
from tools.openhex.board import point  # noqa: E402
from tools.openhex.decide import normalized, openhex_allowed  # noqa: E402
from tools.openhex.state import reconstruct  # noqa: E402

OPENING = {'placeInitialSettlement': 'setup_settlement', 'placeInitialRoad': 'setup_road'}


def reference_mask(oh, engine, state, action, mapping):
    """Enumerate the mapped board's geometry and ask OpenHex which actions it accepts."""
    from openhex.json_codec import _vertex_from_json

    if action.type == 'placeInitialSettlement':
        for vertex, index in mapping.vertex_to_engine.items():
            candidate = oh.Action(type=action.type, player=action.player, vertex=_vertex_from_json(point(vertex)))
            if engine._validate(state, candidate) is None:
                yield {'type': 'build_settlement', 'vertex': index}
    else:
        for (a, b), edge in mapping.edge_to_engine.items():
            candidate = oh.Action(type=action.type, player=action.player,
                                  vertices=tuple(_vertex_from_json(point(v)) for v in (a, b)))
            if engine._validate(state, candidate) is None:
                yield normalized({'type': 'build_road', 'edge': list(edge)})


def opening(replay: dict, *, verify_masks: bool = False):
    oh = reference()
    from openhex.json_codec import _action_to_json, _event_to_json, game_log_from_json, to_json

    config, board, order, _ = game_log_from_json(replay)
    if len(order) != 4:
        raise FoldError('opening labels require a four-player replay')
    state = oh.GameState.new_game(config, board, order)
    rng = ScriptedRng()
    engine = oh.OpenHexEngine(rng=rng)
    static = static_board(replay)
    events = replay['events']
    index = 0
    decisions = []
    while state.is_setup_phase:
        if index >= len(events) or len(decisions) >= 16:
            raise FoldError('expected sixteen opening actions in a completed four-player replay')
        action, draws = action_for(oh, events[index], state)
        if action.type not in OPENING or draws:
            raise FoldError('unexpected action or random outcome during opening placement')
        color = action.player.value
        view = seat_view(to_json(state), color)
        decision = OPENING[action.type]
        mapped, obs, ctx = reconstruct(view, color, static, decision=decision)
        allowed = [normalized(item) for item in openhex_allowed(obs, ctx, mapped)]
        chosen = normalized(chosen_engine(_action_to_json(action), ctx, mapped, ctx['seat']))
        if chosen not in allowed:
            raise FoldError(f'{decision}: opening action missing from the legal mask')
        if verify_masks:
            external = list(reference_mask(oh, engine, state, action, ctx['board_map']))
            if len(external) != len(allowed) or any(item not in allowed for item in external):
                raise FoldError(f'{decision}: reconstructed legal mask differs from OpenHex')
        decisions.append({'seat': ctx['seat'], 'phase': decision, 'view': view,
                          'legal_actions': allowed, 'chosen': allowed.index(chosen)})
        result = engine.execute_action(state, action)
        made = [_event_to_json(event) for event in result.events] if result.success else []
        if not made or made != events[index:index + len(made)] or rng.queue:
            raise FoldError(f'opening events diverged at event {index}')
        index += len(made)
        state = result.state
    if len(decisions) != 16:
        raise FoldError('expected eight settlements and eight roads')
    return static, decisions


def eligibility(pending, root, manifest):
    current = None
    for record, raw in pending:
        shard = record['shard']
        if shard != current:
            path = root / f'shard-{shard:05d}.receipt.json'
            content = path.read_bytes()
            if sha256(content).hexdigest() != manifest['shards'][shard]['receipt_sha256']:
                raise ValueError('fallback audit receipt differs from the corpus manifest')
            faults = {g['seed']: g.get('native_fallbacks') for g in json.loads(content)['games']}
            current = shard
        fallback_count = faults[record['seed']]
        if type(fallback_count) is not int or fallback_count < 0:
            raise ValueError(f"seed {record['seed']}: missing or invalid native fallback provenance")
        yield record, raw, fallback_count


def label(task, *, verify_masks):
    record, raw, fallbacks = task
    if fallbacks:
        return None
    static, choices = opening(json.loads(raw), verify_masks=verify_masks)
    return {**record, 'board': static, 'decisions': choices}


def export(corpus, shards, out, *, workers, verify_masks):
    start = perf_counter()
    path = corpus / 'DONE.json'
    raw_manifest = path.read_bytes()
    manifest = json.loads(raw_manifest)
    producer = source_revision()
    if manifest['kind'] != 'openhex-catanrl-corpus-v1' or BACKEND != 'cython' or producer['dirty']:
        raise ValueError('a sealed replay corpus and clean Cython producer are required')
    engine = verify()
    if engine != manifest['identity']['openhex']:
        raise ValueError('the reference engine differs from the original corpus')
    split = manifest['split']
    train = split['train'][1]
    test = split['test'][1]
    if split['train'] != [0, train] or split['test'] != [train, test] or min(train, test) < 0 or train + test != manifest['selected']:
        raise ValueError('invalid corpus split')
    out.mkdir(parents=True, exist_ok=False)
    pending = eligibility(jobs(corpus, shards, manifest), shards, manifest)
    report = {'kind': 'openhex-catanrl-opening-labels-v1', 'source': producer, 'openhex': engine,
              'corpus_sha256': sha256(raw_manifest).hexdigest(), 'corpus_usage': corpus_usage(manifest),
              'verify_masks': verify_masks,
              'workers': workers, 'splits': {},
              'selection_note': 'Excluding games with native fallbacks can change the policy-label distribution.'}

    with (single_thread_blas(workers),
          ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool):
        def write(destination, name, expected, stats):
            with destination.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as stream:
                for offset in range(0, expected, workers * 4):
                    n = min(expected - offset, workers * 4)
                    batch = list(islice(pending, n))
                    if len(batch) != n or any(task[0]['split'] != name for task in batch):
                        raise ValueError(f'{name}: wrong replay inventory')
                    for row in pool.map(partial(label, verify_masks=verify_masks), batch):
                        if row is None:
                            stats['excluded_with_fallback'] += 1
                            continue
                        stream.write(json.dumps(row, separators=(',', ':')).encode() + b'\n')
                        stats['games'] += 1
                        stats['decisions'] += len(row['decisions'])

        for name in ('train', 'test'):
            expected = split[name][1]
            stats = {'games': 0, 'excluded_with_fallback': 0, 'decisions': 0}
            target = out / f'{name}.jsonl.gz'
            publish(target, partial(write, name=name, expected=expected, stats=stats))
            with target.open('rb') as stream:
                digest = file_digest(stream, 'sha256').hexdigest()
            report['splits'][name] = {**stats, 'replay_count': expected, 'sha256': digest}
    if (next(pending, None) is not None or path.read_bytes() != raw_manifest
            or verify() != engine or source_revision() != producer):
        raise ValueError('corpus or producer changed during the export')
    report['elapsed_s'] = perf_counter() - start
    publish(out / 'DONE.json', lambda path: path.write_text(json.dumps(report, indent=2) + '\n'))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('corpus', 'shards', 'out'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    parser.add_argument('--workers', type=resolve_workers, default=4)
    parser.add_argument('--verify-masks', action='store_true')
    args = parser.parse_args()
    report = export(args.corpus, args.shards, args.out, workers=args.workers, verify_masks=args.verify_masks)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
