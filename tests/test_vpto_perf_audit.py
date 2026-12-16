"""The replay audit must detect a shared writer bug even when arm hashes agree."""
import pytest

np = pytest.importorskip('numpy')
compare_arrays = pytest.importorskip("scripts.vpto_perf_audit").compare_arrays


def test_reconstructed_bytes_include_metadata_and_signed_zero(tmp_path):
    rows = [(21500000, 7, 3, 1, [0., 1.], 1)]
    values = dict(game=np.array([21500000], 'i4'), turn=np.array([7], 'i2'), seat=np.array([3], 'i1'),
                  bot=np.array([1], 'i2'), x=np.array([[0., 1.]], 'f2'), y=np.array([1], 'u1'),
                  shared=np.full(1, np.nan, 'f4'), leaf=np.full(1, np.nan, 'f4'))
    path = tmp_path / 'test.npz'
    np.savez(path, **values)
    compare_arrays(path, rows)
    for key, bad in [('x', np.array([[-0., 1.]], 'f2')), ('bot', np.array([2], 'i2')),
                     ('seat', np.array([3], 'i2')), ('leaf', np.zeros(1, 'f4')),
                     ('y', np.array([[1]], 'u1'))]:
        np.savez(path, **{**values, key: bad})
        with pytest.raises(ValueError, match=f'mismatched {key}'):
            compare_arrays(path, rows)
