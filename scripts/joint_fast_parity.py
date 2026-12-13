"""Offline #322 qualification on the four sealed #305 smoke fixtures."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from scripts import joint_polished as screen, joint_rank
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_fast_picker import AcceleratedPicker
from scripts.joint_native_critic import critic
from tools.openhex.arena import play_game, source_revision
from tools.openhex.client import reference
from tools.openhex.fast_state_copy import fast_engine_type

PINS = {
    '158-greedy': '757137658afb0d36e27abcba2e90126f4031c92b1e08f67517838ad8c300f2d5',
    '158-production': '4559f99ceb8b91654a177322ab0317f961a463b8f59fa098f50723433fb6266c',
    '500-greedy': '2d54ebe849597c1b00e8aa1a223d380fc0bfec3139c85e79007d8510e06beb59',
    '500-production': '0935a1c66da9f7757c88ae9e902cf4ca37ff07b389a773e468c11528178ea3a1',
}


def plans(row):
    return [e['polished_plans'] for e in row['diagnostics'][row['rotation']] if 'polished_plans' in e]


def run(out):
    refuse_existing(out)
    rev = source_revision()
    if rev['dirty'] or screen.joint_u158.BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    critic()
    records = []
    for name, digest in PINS.items():
        path = Path(f'runs/{name}-smoke.json')
        if sha256(path) != digest:
            raise ValueError('wrong smoke fixture')
        cfg = screen.template(name)
        field = name.split('-')[1]
        for i, old in enumerate(json.loads(path.read_bytes())['per_game']):
            arm, seat = divmod(i, 4)
            m = cfg['matchups'][arm]
            specs = [m['candidate'], *m['opponents']]
            bots = []

            from tools.openhex.client import SeatDriver
            original = SeatDriver.__init__

            def logged(self, *args, init=original, **kwargs):
                init(self, *args, **kwargs)
                self.log = print

            class Probe(AcceleratedPicker):
                def __init__(self, *args, seen=bots):
                    super().__init__(*args)
                    seen.append(self)

            with patch.object(SeatDriver, '__init__', logged), patch.object(joint_rank, 'RankedPlanner', Probe), \
                    patch.object(reference(), 'OpenHexEngine', fast_engine_type()):
                row, _ = play_game(cfg['smoke_seed'], seat, specs, cfg['max_actions'])
            if row["crash"]:
                print(row["turn_order"], row["bridge_errors"], row["rejected"], row["actions"], row.get("plugin_diagnostics"), flush=True)
            screen.joint_u158.validate(row, field)
            if len(bots) != (4 if field == 'production' else 1) or not bots[seat if len(bots) == 4 else 0].calls:
                raise ValueError('fast path inactive')
            keys = ('seed', 'rotation', 'seats', 'winner_position', 'vp', 'actions', 'action_trace_sha256')
            same = all(row[k] == old[k] for k in keys) and plans(old) == plans(row)
            print(name, arm, seat, same, row['seconds'], flush=True)
            records.append(dict(name=name, arm=arm, same=same, plans=plans(row),
                                **{k: row[k] for k in (*keys, 'seconds')}))
    if source_revision() != rev or len(records) != 32:
        raise ValueError('incomplete or changed producer')
    passed = all(r['same'] for r in records)
    receipt = dict(source=rev, fixtures=PINS, workers=1, dtype='float32 Accelerate',
                   lazy=True, typed=True, passed=passed, games=records)
    publish(out, lambda p: p.write_text(json.dumps(receipt, allow_nan=False)))
    if not passed:
        raise ValueError('trace parity failed')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
