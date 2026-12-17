import io
import random
import zipfile

import pytest

from scripts import vpto_perf_deflate as probe


@pytest.mark.parametrize('level', [0, 1, 6, 9])
@pytest.mark.parametrize('blocks', [0, 1, 3, 19])
def test_parallel_member(level, blocks):
    def build(workers):
        buf = io.BytesIO()
        rng = random.Random(1347)
        expected = []
        with zipfile.ZipFile(buf, 'w') as z:
            info = zipfile.ZipInfo('x.npy')
            info.compress_type = zipfile.ZIP_DEFLATED
            with probe.parallel_member(z, info, workers=workers, level=level) as member:
                for i in range(blocks):
                    block = rng.randbytes(9000 + i) if i % 2 else bytes(1000 + i)
                    expected.append(block)
                    scratch = bytearray(block)
                    member.write(memoryview(scratch))
                    scratch[:] = b'x' * len(scratch)
                    member.write(b'')
            z.writestr('other', b'untouched')
        with zipfile.ZipFile(buf) as z:
            assert z.testzip() is None
            assert z.read('x.npy') == b''.join(expected)
            assert z.read('other') == b'untouched'
        return buf.getvalue()

    assert build(1) == build(2)


def test_worker_exception_propagates(monkeypatch):
    def fail(data, level):
        raise RuntimeError('failed segment')

    monkeypatch.setattr(probe, '_segment', fail)
    with zipfile.ZipFile(io.BytesIO(), 'w') as archive:
        info = zipfile.ZipInfo('x.npy')
        info.compress_type = zipfile.ZIP_DEFLATED
        with pytest.raises(RuntimeError, match='failed segment'):
            with probe.parallel_member(archive, info, workers=2, level=6) as member:
                member.write(b'fail')


@pytest.mark.parametrize('level', [0, 1, 6, 9])
def test_prepacked(level):
    blocks = [b'', random.Random(41).randbytes(300000), bytes(45000), b'last']
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        info = zipfile.ZipInfo('x.npy')
        info.compress_type = zipfile.ZIP_DEFLATED
        probe.write_prepacked(z, info, b'header', (probe.pack_game(x, level) for x in blocks), level=level)
    with zipfile.ZipFile(buf) as z:
        assert z.read(info.filename) == b'header' + b''.join(blocks)


def test_prepacked_refuses_damage():
    block, check = probe.pack_game(b'game', 6)
    for damaged in [(block, check + 1), (block + probe._END, check), (block[:-4], check)]:
        with zipfile.ZipFile(io.BytesIO(), 'w') as z:
            info = zipfile.ZipInfo('x.npy')
            info.compress_type = zipfile.ZIP_DEFLATED
            with pytest.raises((ValueError, probe.zlib.error)):
                probe.write_prepacked(z, info, b'header', [damaged], level=6)
