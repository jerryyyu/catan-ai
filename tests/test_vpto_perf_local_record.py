from concurrent.futures import ThreadPoolExecutor

import pytest

from scripts import onpolicy_rows, vpto_perf_local_record as probe
from tools.openhex import board, client, state


def test_refuse_worker_thread():
    with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match='standalone'):
        pool.submit(probe.play, None).result()


requires_reference = pytest.mark.skipif(
    not (client.REFERENCE / 'openhex/engine.py').exists(), reason='requires pinned OpenHex checkout')


@requires_reference
def test_two_games_keep_only_public_geometry_within_each_game(monkeypatch):
    original = client.LocalTable
    seen = []

    def run(task):
        table = client.LocalTable(task)
        static = table.static_board()['board']
        for i, player in enumerate(table.state.players):
            resource = next(iter(table.oh.Resource))
            player.hand[resource] = i + 1
            table.state.bank[resource] -= i + 1
        color = table.colors[0]
        for _ in range(2):
            view = table.view(color)['state']
            _, observation, _ = state.reconstruct(view, color, static)
            seen.append(observation)
            table.state.players[0].hand[resource] += 1
            table.state.bank[resource] -= 1
        return table.colors

    expected = run(7)
    baseline = seen.copy()
    seen.clear()
    monkeypatch.setattr(onpolicy_rows, 'play', run)
    for _ in range(2):
        result, audit = probe.play(7)
        assert result == expected
        assert audit == dict(offline_views='transfer-public-board-v1', serialized=2, transferred=2,
                             board_hits=1, board_misses=1)
        assert client.LocalTable is original and state.engine_board is board.engine_board
    assert seen == baseline * 2
    assert seen[0].players != seen[1].players
    assert seen[0].board is seen[1].board
    assert seen[0].board is not seen[2].board


@requires_reference
def test_restore_after_failure_and_reject_unused_cache(monkeypatch):
    original = client.LocalTable

    def fail(_):
        assert client.LocalTable is not original and state.engine_board is not board.engine_board
        raise ValueError('failed game')

    monkeypatch.setattr(onpolicy_rows, 'play', fail)
    with pytest.raises(ValueError, match='failed game'):
        probe.play(None)
    assert client.LocalTable is original and state.engine_board is board.engine_board

    def no_reconstruction(_):
        table = client.LocalTable(7)
        return table.view(table.colors[0])

    monkeypatch.setattr(onpolicy_rows, 'play', no_reconstruction)
    with pytest.raises(RuntimeError, match='repeated reconstruction'):
        probe.play(None)
    assert client.LocalTable is original and state.engine_board is board.engine_board
