"""Read-only verification of a solo pilot; actor labels do not prove human play."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from catan_ai import serving
from catan_ai.bots import make_policy
from catan_ai.experiments import source_files
from scripts.pilot_replay import Record, main, replay, seat_number

CLAIM_LIMIT = ('Solo usability pilot only. Actor labels and recorded durations are not independent evidence of human '
               'participation, experience or clock accuracy. Human timings exclude thinking time. Partial-turn totals '
               'may be incomplete. No three-human transfer or randomized strength estimate is inferred.')


def audit(record: Record) -> Record:
    if record['schema'] != 2 or record['source'] != source_files():
        raise ValueError('run this audit with the solo match frozen source')
    human = seat_number(record['human_seat'], 'invalid human seat')
    if record['opponent'] not in serving.OPPONENTS:
        raise ValueError('opponent does not support deterministic solo replay')
    bots = {seat: make_policy(record['opponent'], record['seed'] * 31 + seat) for seat in range(4) if seat != human}
    saved = {key: record[key] for key in serving.IDENTITY_KEYS if key in record}
    if any(serving.identity(bot) != saved for bot in bots.values()):
        raise ValueError('saved checkpoint unavailable or changed')
    match = replay(record, bots)
    return {'replay_valid': True, 'completed': match.winner is not None, 'opponent': record['opponent'],
            'human_seat': human, 'human_won': None if match.winner is None else match.winner == human, **match.timing,
            'human_participation_verified': False, 'experience_verified': False, 'claim_limit': CLAIM_LIMIT}


if __name__ == '__main__':
    main(audit, __doc__)
