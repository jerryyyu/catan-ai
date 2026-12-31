
import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')


from scripts import arch_bakeoff as ab
from scripts.train_value_v2 import symmetry_index


def test_twelve_symmetries_are_permutations():
    perms = symmetry_index(torch).numpy()
    assert perms.shape[0] == 12
    for p in perms:
        assert sorted(p.tolist()) == list(range(ab.WIDTH))
