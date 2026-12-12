"""Public OH1 train replays only. Never synthesize a candidate from an observed action."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile, ZIP_STORED

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import pack
from scripts.joint_inputs import ReplayEncoder
from scripts.joint_openhex import JointExtractor, ohr, res_map, typed_fold
from scripts.openhex_build import verify
from scripts.openhex_clone_data import Unmapped
from tools.openhex.arena import source_revision

SPEC = Path('experiments/joint-172-public.json')
SKIP_OFFERS = {'offer_repeated_this_turn', 'offer_over_per_turn_cap', 'offer_outside_candidate_shapes'}


class PublicExtractor(JointExtractor):
    def __init__(self, replay):
        super().__init__(replay, ReplayEncoder())
        self.skipped = Counter()

    def decide(self, state, color, a):
        if a['type'] != 'proposeTrade':
            return super().decide(state, color, a)
        if a.get('counterTo') is not None:
            # Off-turn proposals are absent from the bridge menu. Preserve the
            # reference engine transition and subsequent standing-offer replies.
            self.skipped['counter_offer'] += 1
            return
        try:
            return super().decide(state, color, a)
        except Unmapped as exc:
            if str(exc) not in SKIP_OFFERS or self.decisions:
                raise
            self.skipped[str(exc)] += 1
            self.pending.clear()
            # The public offer is observable after this decision. Keep it in
            # subsequent history even though it cannot supervise this menu.
            self.history.append(dict(seat=self.order.index(color), action=dict(
                type='offer_trade', give=res_map(a['offering']), receive=res_map(a['requesting']))))


def inventory(meta):
    cfg = json.loads(SPEC.read_bytes())
    decl = json.loads(Path('experiments/openhex-rows-v1.json').read_bytes())
    for name, digest in cfg['meta'].items():
        if sha256(meta / name) != digest:
            raise ValueError('changed archive metadata')
    done = json.loads((meta / 'DONE.json').read_bytes())
    if done['config'] != decl or done['openhex'] != verify():
        raise ValueError('archive config or engine mismatch')
    start, count = decl['split']['train']
    selected = {}
    for i, lo in enumerate(range(start, start + count, decl['shard_games'])):
        shard = json.loads((meta / f'train-{i:04d}.json').read_bytes())
        hi = min(start + count, lo + decl['shard_games'])
        if shard['split'] != 'train' or shard['seeds'] != [lo, hi-1]:
            raise ValueError('archive training bounds differ')
        for key in range(lo, hi):
            gid = shard['game_ids'][str(key)]
            if not re.fullmatch('[0-9a-f]{16}', gid) or ohr.is_test(gid, decl['openhex']['test_first_byte_below']):
                raise ValueError('unexpected or held-out game')
            selected[key] = (gid, shard['source_sha256'][str(key)])
    ids = [gid for gid, _ in selected.values()]
    if len(set(ids)) != count or ohr.text_sha256(ids) != cfg['train_ids_sha256']:
        raise ValueError('training inventory mismatch')
    return selected, done['skipped_games'], decl['openhex']['config']


def read(archive, gid, digest, config):
    raw = (archive / 'replays' / f'{gid}.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('changed public replay')
    replay = json.loads(raw)
    ids = [p['botId'] for p in replay['players']]
    if (replay['gameId'] != gid or replay['status'] != 'completed' or replay['config'] != config
            or len(ids) != 4 or len(set(ids)) != 4 or replay['winnerBotId'] not in ids):
        raise ValueError('invalid public replay')
    return replay


def convert(replay, extractor_cls=PublicExtractor):
    extractor = extractor_cls(replay)
    final = typed_fold()(replay, extractor.on_action)
    winner = final.winner.value
    if {p['color']: p['botId'] for p in replay['players']}[winner] != replay['winnerBotId']:
        raise ValueError('public winner mismatch')
    rows = []
    for inputs, labels, seat, phase in extractor.rows:
        labels['value'] = (extractor.order.index(winner) - seat) % 4
        if phase == 'setup_road':
            labels['placement_value'] = labels['value']
        rows.append((inputs, labels))
    if sum('placement_value' in y for _, y in rows) != 8:
        raise ValueError('incomplete public setup')
    if extractor_cls is not PublicExtractor:
        return rows, extractor.skipped, dict(
            recovered=extractor.recovered, checked=extractor.checked,
            newly_supervised_rejects=extractor.newly_supervised_rejects,
            masked_followups=extractor.masked_followups, masked_rejects=extractor.masked_rejects)
    return rows, extractor.skipped


def shard(selected, index):
    if index not in range(16):
        raise ValueError('unexpected public shard')
    return dict(list(selected.items())[index*100:(index+1)*100])


def run(archive, meta, out, index, *, extractor_cls=PublicExtractor):
    start = time.monotonic()
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython checkout')
    selected, failed, config = inventory(meta)
    selected = shard(selected, index)
    out.mkdir(parents=True, exist_ok=False)
    path = out / 'games.zip'
    outcomes, excluded = [], {}
    with ZipFile(path, 'x', ZIP_STORED) as writer:
        for key, (gid, digest) in selected.items():
            if gid in failed:
                excluded[gid] = 'failed_reference_fold'
                continue
            replay = read(archive, gid, digest, config)
            if any(e['type'] == 'playerLeft' for e in replay['events']):
                excluded[gid] = 'player_left'
                continue
            rows, skipped, *extra = convert(replay, extractor_cls)
            writer.writestr(str(key), pack(rows))
            outcomes.append(dict(seed=key, game_id=gid, winner=replay['winnerBotId'], rows=len(rows),
                                 policy=sum(y['policy'] >= 0 for _, y in rows), skipped=skipped))
            if extra:
                outcomes[-1]['counters'] = extra[0]
            if len(outcomes) % 50 == 0:
                print(len(outcomes), round(time.monotonic()-start, 2), flush=True)
    if source_revision() != revision or shard(inventory(meta)[0], index) != selected or len(outcomes) + len(excluded) != len(selected):
        raise ValueError('inconsistent public inventory')
    report = dict(schema='joint-cache-v1', source='public', split='train', index=index, revision=revision,
                  backend=BACKEND, workers=1, outcomes=outcomes, excluded=excluded, truncated_seeds=[],
                  input_sha256=sha256(SPEC), archive_sha256=sha256(path), elapsed_s=time.monotonic()-start)
    publish(out / 'DONE.json', lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('archive', 'meta', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('index', type=int)
    run(**vars(parser.parse_args()))
