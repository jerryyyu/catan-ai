"""Verify the Mini's selected Greedy opponent before and after a paired DEV screen."""

import json
import math
from pathlib import Path

from scripts.artifact_guard import sha256
from tools.openhex import catanrl
from tools.openhex.arena import AdmissionRefused, external_poll_summary

SPEC = Path('experiments/joint-172-greedy.json')
OPPONENT = catanrl.SEAT_SPEC + ':openhex-v2'


def qualified(cfg, spec, root=Path('runs/qualification-input')):
    from scripts.openhex_catanrl_benchmark import check_v2_qualification
    pins = cfg['qualification']
    config = root / 'qualification-ready.json'
    if (sha256(config) != pins['config_sha256'] or spec != OPPONENT
            or any(m['opponents'] != [spec]*3 for m in cfg['matchups'])):
        raise AdmissionRefused('wrong Greedy qualification or field')
    expected = check_v2_qualification(root/'qualification/qualification.json', cfg,
                                      pins['summary_sha256'], pins['arm_sha256'], config)
    live = catanrl.identity(catanrl.ROOT/'runs/external/catanrl', 'openhex-v2')
    if expected != {spec: live}:
        raise AdmissionRefused('Greedy differs from selected comparator')
    return live


def check_external(receipt, cfg, admission):
    pin = admission['policies'][OPPONENT]['qualified_external']
    if receipt.get('catanrl') != {OPPONENT: pin}:
        raise ValueError('wrong runtime Greedy identity')
    for row in receipt['per_game']:
        if row['candidate_won'] != (row['winner_position'] == row['rotation']):
            raise ValueError('inconsistent winner')
        expected = {str(i) for i in range(4) if i != row['rotation']}
        polls = row['plugin_diagnostics']
        if set(polls) != expected:
            raise ValueError('wrong external seats')
        for poll in polls.values():
            if not poll['poll_ms'] or any(not math.isfinite(t) or t < 0 for t in poll['poll_ms']):
                raise ValueError('missing or invalid Greedy timings')
    summary = external_poll_summary(receipt['per_game'])
    if summary != receipt['external_poll_ms']:
        raise ValueError('Greedy latency summary changed')
    return summary['poll_ms']['p95'] <= cfg['max_poll_ms']


if __name__ == '__main__':
    import argparse
    from scripts.joint_field import PRIOR, verify_screen
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    cfg = json.loads(SPEC.read_bytes())
    prior = json.loads(PRIOR.read_bytes())
    if any(cfg[k] != prior[k] for k in ('picker', 'fit', 'fit_revision', 'artifacts')):
        raise ValueError('picker differs from production-field experiment')
    verify_screen(args.folder, SPEC)
