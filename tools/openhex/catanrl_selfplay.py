"""Offline OpenHex replays for self-play with the complete pinned greedy bot."""

from .arena import play_game
from .catanrl import SEAT_SPEC

SELFPLAY_VARIANT = 'openhex-v1'


def replay_from_table(table, seed: int, variant: str) -> dict:
    """Build the archive replay shape for offline folding, including chance outcomes."""
    from openhex.json_codec import game_log_to_json

    if table.state.winner is None or table._events is None:
        raise ValueError('a completed game with recorded reference events is required')
    replay = game_log_to_json(table.config, table.board, table.state.turn_order, [])
    colors = table.colors
    players = [{'color': color, 'seat': seat, 'name': f'catanrl-4p-greedy-v2-{variant}',
                'botId': f'greedy-seat-{seat}'} for seat, color in enumerate(colors)]
    replay.update(gameId=f'catanrl-selfplay-v1-{seed}', seed=seed, mode='4p', status='completed',
                  winnerBotId=players[colors.index(table.state.winner.value)]['botId'],
                  players=players, events=table._events, actionLog=table.log)
    return replay


def generate_game(seed: int, max_actions: int = 5000, variant: str = SELFPLAY_VARIANT) -> tuple[dict, dict | None]:
    """Play four frozen seats and export a replay only for a healthy terminal game."""
    replay = None

    def capture(table):
        nonlocal replay
        replay = replay_from_table(table, seed, variant)

    row, _ = play_game(seed, 0, [f'{SEAT_SPEC}:{variant}'] * 4, max_actions, capture_replay=capture)
    return row, replay
