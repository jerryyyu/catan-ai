"""Extract verified decisions from existing tiles self-play records."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

from artifact_guard import producer_provenance
from reencode_v2 import replay

ROOT_IDENTITY = '238914d01ecba1427e4a86527bb593ad145756873fd4c8ad446125826660da5e'
POLICY = 'planner_pv2_tiles'


class Decisions:
    def __init__(self):
        self.events = []
        self.inputs = []
        self.targets = []

    def capture(self, game, view, bot, chosen):
        from catan_ai.encoding import encode

        # Public events are stored once. Each row points to its strictly prior prefix.
        self.events.extend(event['public'] for event in game.events[len(self.events):])
        index = len(self.inputs)
        legal = view.legal_actions(view.seat)
        if chosen not in legal and chosen['type'] != 'offer_trade':
            raise ValueError(f'engine action missing from the legal list at decision {index}')
        # Offers have open-ended payloads. The engine validates the chosen offer on apply.
        features = encode(view, bot._world(view))
        self.inputs.append({
            'decision': index,
            'seat': view.seat,
            'phase': view.phase,
            'history_length': len(self.events),
            'features': features,
            'legal_actions': legal,
        })
        self.targets.append({
            'decision': index,
            'chosen_action': chosen,
            'opponent_hands': [
                {'seat': seat, 'resources': dict(player.resources),
                 'development': [card for card, _ in player.development]}
                for seat, player in enumerate(game.players) if seat != view.seat
            ],
        })


def write_json(path, data):
    raw = json.dumps(data, separators=(',', ':')).encode()
    with path.open('xb') as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def extract(source, witness, output, seeds):
    started = monotonic()
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['identity_sha256'] != ROOT_IDENTITY or manifest['config']['policy'] != POLICY:
        raise ValueError('source manifest does not identify the pinned tiles corpus')
    proof = json.loads(witness.read_text())
    if proof['split'] != 'train':
        raise ValueError('the initial extract must use training seeds')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('provide distinct seeds')
    provenance = producer_provenance()
    output.mkdir(parents=True, exist_ok=False)
    games = []
    for seed in seeds:
        path = source / 'games' / f'{seed}.json'
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if proof['source_sha256'].get(str(seed)) != digest:
            raise ValueError(f'{seed}: source does not match the shard sidecar')
        record = json.loads(raw)
        rows = Decisions()
        _, _, _, _, replay_digest, truncated = replay(
            (seed, path, ROOT_IDENTITY, 'end_turn', 3, manifest['config']['max_turns'], POLICY),
            on_decision=rows.capture,
        )
        if replay_digest != digest:
            raise ValueError(f'{seed}: source changed while replaying')
        entry = {'seed': seed, 'source_sha256': digest, 'winner': record['winner'],
                 'truncated': truncated, 'rows': 0}
        if not truncated:
            entry['rows'] = len(rows.inputs)
            entry['inputs_sha256'] = write_json(
                output / f'{seed}.inputs.json', {'history': rows.events, 'decisions': rows.inputs},
            )
            for target in rows.targets:
                target['winner'] = record['winner']
            entry['targets_sha256'] = write_json(output / f'{seed}.targets.json', rows.targets)
        games.append(entry)
    receipt = {'schema': 1, 'config': {'policy': POLICY, 'seeds': seeds, 'source_identity': ROOT_IDENTITY,
                                     'witness_sha256': hashlib.sha256(witness.read_bytes()).hexdigest()},
               'games': games, 'rows': sum(g['rows'] for g in games),
               'truncations': sum(g['truncated'] for g in games),
               'provenance': provenance, 'seconds': monotonic() - started}
    write_json(output / 'DONE.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--witness', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--first-seed', type=int, required=True)
    parser.add_argument('--games', type=int, required=True)
    args = parser.parse_args()
    receipt = extract(args.source, args.witness, args.output,
                      list(range(args.first_seed, args.first_seed + args.games)))
    print(f"{receipt['rows']} verified decisions, {receipt['truncations']} truncations")


if __name__ == '__main__':
    main()
