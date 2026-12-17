"""Offline on-policy probe for a dedicated serial worker. Never install in a server.

Use play(task) in place of onpolicy_rows.play(task) for a scratch comparison.
The caller still selects the seat, checks its identity and verifies the result.
Keep diagnostics separate from the original game and shard contents.
"""
from scripts.vpto_perf_fresh_view import fresh_views
from scripts.vpto_perf_prod_board import local_board


def play(task):
    """Return (original result, diagnostics) with both optimizations scoped to one game."""
    from scripts import onpolicy_rows

    with fresh_views() as counts, local_board() as board:
        result = onpolicy_rows.play(task)
    if board.misses != 1 or not board.hits:
        raise RuntimeError('expected repeated reconstruction on one public board')
    return result, {
        'offline_views': 'transfer-public-board-v1',
        **counts,
        'board_hits': board.hits,
        'board_misses': board.misses,
    }
