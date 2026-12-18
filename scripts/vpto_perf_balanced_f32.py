"""Offline global-token FP32 probe for a private serial P1 or encoder-v3 model.

Ordinary 32-row slicing can introduce a singleton projection on a 33-row menu,
changing v3 logits on Apple Silicon. Keep every original 128-row boundary,
and split only when at least 32 rows will remain. This is a qualification
candidate, not a guarantee that Accelerate uses identical arithmetic across sizes.
"""


def balanced_forward(net, rows, *, standardize=True, verify=True):
    """Return logits without changing the model or its dispatch.

    Leave verification on until the exact build and workload have passed
    byte and replay checks. Both paths call the same global-token kernel.
    """
    mod = net._native_mod
    engine = net._native_engine
    if (net.dtype_name != 'float32' or engine is None or not getattr(mod, 'HAS_ACCELERATE', False)
            or not hasattr(mod, 'forward_global_f32')):
        raise ValueError('requires native float32 Accelerate global-token scoring')
    x = net.np.ascontiguousarray(rows, dtype=net.np.float32)
    if x.ndim != 2 or x.shape[1] != len(net.mean):
        raise ValueError('expected a matrix matching the model width')
    out = net.np.empty(len(x), dtype=net.np.float32)
    forward = mod.forward_global_f32
    for start in range(0, len(x), 128):
        end = min(start + 128, len(x))
        pos = start
        while end - pos >= 64:
            forward(engine, x[pos:pos + 32], out[pos:pos + 32], standardize)
            pos += 32
        forward(engine, x[pos:end], out[pos:end], standardize)
        if verify and pos != start:
            ref = net.np.empty(end - start, dtype=net.np.float32)
            forward(engine, x[start:end], ref, standardize)
            if ref.tobytes() != out[start:end].tobytes():
                raise ArithmeticError(f'global logits differ in rows [{start}, {end})')
    return out
