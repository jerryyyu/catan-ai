"""Validate a private room replay; registration is not proof of human participation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from catan_ai.experiments import source_files
from catan_ai.rooms import replay_bot
from scripts.pilot_replay import Record, main, replay, seat_number

CLAIM_LIMIT = ('Pilot only. Registration and actor labels cannot establish actual human play. Durations are recorded '
               'values, not independent clock verification. Turn totals group non-setup actions by engine turn, '
               'including responses on opponents turns; partial-turn totals may be incomplete. No randomized strength '
               'comparison is inferred.')


def audit(record: Record) -> Record:
    if record['schema'] != 1 or record['source'] != source_files():
        raise ValueError('run this audit with the room’s frozen source')
    seat = seat_number(record['bot_seat'], 'invalid bot seat')
    participants = record['participants']
    if set(participants) != {str(s) for s in range(4) if s != seat}:
        raise ValueError('three registered human seats required')
    for p in participants.values():
        if p['consent'] is not True or type(p['completed_matches']) is not int or p['completed_matches'] < 0:
            raise ValueError('invalid consent or experience registration')
    match = replay(record, {seat: replay_bot(record)})
    return {'replay_valid': True, 'completed': match.winner is not None, 'bot': record['bot'], 'bot_seat': seat,
            'bot_won': None if match.winner is None else match.winner == seat,
            'registered_experienced_seats': sum(p['completed_matches'] >= 50 for p in participants.values()),
            **match.timing, 'human_participation_verified': False, 'claim_limit': CLAIM_LIMIT}


if __name__ == '__main__':
    main(audit, __doc__)
