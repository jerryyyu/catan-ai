"""Offline R19 latency probe. Reserve the caller plus one or two private CPU threads.

Set math thread limits before importing NumPy. Keep the original input projections
and output head intact. Changing their batch sizes can change the last bits.
Requalify each BLAS build and lane count against stock before timing.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from threading import current_thread
from types import MethodType

import numpy as np

from scripts.vpto_perf_prod_dense import _encode
from scripts.vpto_perf_prod_norm import normalized_value


@contextmanager
def lane_value(net, *, lanes, verify=True, prebuilt=None):
    """Yield one private model for serial calls on this thread within the context.

    The caller computes the last slice. Only standardized model evaluation
    uses the pool. No observation, serving context or planner runs on a helper.
    """
    if type(lanes) is not int or lanes not in (2, 3):
        raise ValueError('reserve two or three lanes including caller')
    if any(os.environ.get(k) != '1' for k in (
            'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('require single-thread math')
    local = normalized_value(net, verify=verify, prebuilt=prebuilt)
    serial = local._numpy_forward_standardized
    owner = current_thread()
    active = True

    def forward(self, x):
        if not active or current_thread() is not owner:
            raise RuntimeError('use only on original thread within context')
        if len(x) < 6:
            return serial(x)
        h = np.concatenate([self._lin(x[:, self.tidx], 'tile'), self._lin(x[:, self.pidx], 'player'),
                            self._lin(x[:, self.gidx], 'glob')[:, None]], axis=1)
        h += self.embed
        pieces = np.array_split(h, lanes)
        jobs = [pool.submit(_encode, self, a, compact=True) for a in pieces[:-1]]
        end = _encode(self, pieces[-1], compact=True)
        last = np.concatenate([job.result() for job in jobs] + [end])
        y = self._lin(self._ln(last, 'norm'), 'head')[:, 0]
        if verify:
            ref = net._numpy_forward_standardized(x)
            if y.shape != ref.shape or y.dtype != ref.dtype or y.tobytes() != ref.tobytes():
                raise ArithmeticError('parallel v3 logits differ from reference')
        return y

    with ThreadPoolExecutor(max_workers=lanes - 1) as pool:
        local._numpy_forward_standardized = MethodType(forward, local)
        try:
            yield local
        finally:
            active = False
