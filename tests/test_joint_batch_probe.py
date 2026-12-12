from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_batch_probe import compare, KEYS, serve  # noqa: E402


class Encoder:
    def encode(self, graph, history):
        return graph + history


def test_batch_routing_and_invalid_output():
    requests = [(np.full((1, 2), i), np.array([[1, 3]])) for i in (4, 1, 2)]
    results = serve(Encoder(), 'cpu', requests)
    for result, (graph, history) in zip(results, requests, strict=True):
        np.testing.assert_array_equal(result, graph + history)
    with pytest.raises(ValueError):
        serve(Encoder(), 'cpu', [(np.array([[np.nan]]), np.array([[1]]))])


def test_trace_must_match_even_if_winner_unchanged():
    row = dict.fromkeys(KEYS, 1)
    assert compare({1: row}, {1: dict(row, seconds=3)}) == []
    assert compare({1: row}, {1: dict(row, action_trace_sha256='other')}) == [1]
