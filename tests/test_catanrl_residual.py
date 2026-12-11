import ctypes as ct
import shutil

import numpy as np
import pytest

from tools.openhex.catanrl_residual import build, verify


@pytest.mark.skipif(not shutil.which('c++'), reason='native residual tests need a C++ compiler')
def test_residual_kernel_keeps_addition_order_and_signed_zero(tmp_path):
    target = tmp_path / 'kernel'
    pin = build(target)
    binary, verified = verify(target)
    assert verified == pin
    library = ct.CDLL(str(binary))
    for name, term_count in (('forward_two', 2), ('forward_four', 4)):
        fn = getattr(library, name)
        fn.argtypes = [ct.c_void_p] * (term_count + 2) + [ct.c_int] * 3 + [ct.c_ssize_t] * 2
        fn.restype = None
        update = np.tile(np.array([1e8, -0., 1, -5], dtype=np.float32), (2, 2, 1))
        previous = np.full_like(update, -0.)
        additions = [np.tile(np.array([-1e8, -0., 1, 2], dtype=np.float32), (2, 2, 1))]
        additions.extend(np.full_like(update, -0.) for _ in range(term_count - 2))
        if term_count == 4:
            additions[-1][:, :, 0] = 3
        valid = np.array([[[1], [0]]], dtype=np.float32)
        summed = update.copy()
        for addition in additions:
            summed = summed + addition
        activated = np.where(summed < 0, np.float32(0), summed)
        expected = (previous + activated) * valid
        tensors = (update, previous, *additions, valid)
        fn(*(x.ctypes.data for x in tensors), *update.shape, 0, 1)
        assert update.tobytes() == expected.tobytes()

    with binary.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='differs from its local build receipt'):
        verify(target)
