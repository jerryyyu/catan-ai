"""Offline search NPZ writer experiment. Different archive identity, same decoded bytes.

Use only on fresh scratch archives. No global zipfile patch, producer change or
worker pool inside a game. Budget one feeder plus the specified compressors.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import zipfile
import zlib


def _segment(data, level):
    # Finish on a byte boundary with BFINAL clear. Independent segments
    # cannot refer back across the boundary, so concatenation is legal.
    z = zlib.compressobj(level, zlib.DEFLATED, -15)
    return z.compress(data) + z.flush(zlib.Z_SYNC_FLUSH)


class _Ordered:
    def __init__(self, pool, workers, level):
        self.pool = pool
        self.limit = workers * 2
        self.level = level
        self.pending = deque()

    def compress(self, data):
        if not memoryview(data).nbytes:
            return b''
        self.pending.append(self.pool.submit(_segment, bytes(data), self.level))
        if len(self.pending) >= self.limit:
            return self.pending.popleft().result()
        return b''

    def flush(self):
        # One terminal empty block, including when there were no writes.
        tail = zlib.compressobj(self.level, zlib.DEFLATED, -15).flush()
        return b''.join(f.result() for f in self.pending) + tail


@contextmanager
def parallel_member(archive, info, *, workers, level):
    """Write game-sized segments to a new member. Discard the archive on any error."""
    if workers < 1 or not 0 <= level <= 9 or info.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError('expected positive workers, zlib level 0–9 and a deflated member')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        with archive.open(info, 'w', force_zip64=True) as member:
            # CPython-specific seam. Keep its CRC, sizes, data descriptor and ZIP64.
            if not isinstance(getattr(member, '_compressor', None), type(zlib.compressobj())):
                raise RuntimeError('unsupported zipfile compressor')
            member._compressor = _Ordered(pool, workers, level)
            yield member


def pack_game(data, level):
    """Alternative worker-side wire format. Only for trusted local worker payloads."""
    block = _segment(data, level)
    return block, zlib.adler32(data)


_END = zlib.compressobj(6, zlib.DEFLATED, -15).flush()


class _Reuse:
    block = None

    def compress(self, data):
        block, self.block = self.block, None
        if block is None:
            raise RuntimeError('missing segment')
        return block

    def flush(self):
        return _END


def write_prepacked(archive, info, header, games, *, level):
    """Re-use a stream of pack_game results. Discard scratch archive on error.

    Inflate each segment once so zipfile still computes the real CRC and
    uncompressed size. No concatenated uncompressed matrix is allocated.
    """
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError('expected a deflated member')
    with archive.open(info, 'w', force_zip64=True) as member:
        if not isinstance(getattr(member, '_compressor', None), type(zlib.compressobj())):
            raise RuntimeError('unsupported zipfile compressor')
        reuse = _Reuse()
        member._compressor = reuse
        reuse.block = _segment(header, level)
        member.write(header)
        for block, checksum in games:
            dec = zlib.decompressobj(-15)
            data = dec.decompress(block + _END)
            if not dec.eof or dec.unused_data or zlib.adler32(data) != checksum:
                raise ValueError('invalid game segment')
            reuse.block = block
            member.write(data)
