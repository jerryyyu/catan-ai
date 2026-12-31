"""Replay a recorded pilot match: every bot decision must repeat exactly. Shared by the solo and room audits, which are
read-only and never treat actor labels as proof of human play."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from catan_ai.bots import Policy
from catan_ai.engine import Game
from catan_ai.observation import Observation

Record = dict[str, Any]
STEP_BUDGET_S, TURN_BUDGET_S = 2, 10


@dataclass(frozen=True, slots=True)
class Replay:
    winner: int | None
    timing: dict[str, float | int | None]    # the receipt's recorded counts and durations


def seat_number(value: object, error: str) -> int:
    if type(value) is not int or value not in range(4):
        raise ValueError(error)
    return value


def seconds(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError('invalid recorded action time')
    return value


def replay(record: Record, bots: Mapping[int, Policy]) -> Replay:
    """Apply the trace, re-deciding every seat in ``bots``."""
    game = Game.new(record['names'], record['seed'])
    steps: list[float] = []
    turns: defaultdict[tuple[int, int], float] = defaultdict(float)
    for row in record['trace']:
        seat, spent = seat_number(row['seat'], 'invalid action seat'), seconds(row['seconds'])
        bot = bots.get(seat)
        if row['actor'] != ('human' if bot is None else 'bot'):
            raise ValueError('actor label differs from the registered seat')
        if bot is not None:
            if bot.choose(Observation.for_policy(game, seat, bot), seat) != row['action']:
                raise ValueError('bot decision differs from frozen replay')
            steps.append(spent)
            if not game.phase.startswith('setup'):
                turns[seat, game.turn] += spent
        game.apply(seat, row['action'])
    if game.winner != record['winner'] or game.turn != record['turn']:
        raise ValueError('terminal metadata differs from replay')
    return Replay(game.winner, {
        'recorded_human_actions': len(record['trace']) - len(steps), 'recorded_bot_actions': len(steps),
        'maximum_recorded_bot_step_seconds': max(steps, default=None),
        'maximum_recorded_bot_turn_seconds': max(turns.values(), default=None),
        'recorded_step_budget_violations': sum(t > STEP_BUDGET_S for t in steps),
        'recorded_turn_budget_violations': sum(t > TURN_BUDGET_S for t in turns.values())})


def main(audit: Callable[[Record], Record], description: str | None) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.record.read_bytes()
    result = {**audit(json.loads(raw)), 'record_sha256': hashlib.sha256(raw).hexdigest()}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))
