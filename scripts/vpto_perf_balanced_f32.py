"""Offline global-token FP32 probe for a private serial P1 or encoder-v3 model.

Ordinary 32-row slicing can introduce a singleton projection on a 33-row menu,
changing v3 logits on Apple Silicon. Keep every original 128-row boundary,
and split only when at least 32 rows will remain. This is a qualification
candidate, not a guarantee that Accelerate uses identical arithmetic across sizes.
"""


def balanced_forward(net, rows, *, standardize=True, verify=True, qk8=False):
    """Return logits without changing the model or its dispatch.

    Leave verification on until the exact build and workload have passed
    byte and replay checks. The optional QK8 entry
    requires a private engine built by the module from #546. Check even
    unsplit QK8 calls against the original global-token kernel.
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
    reference = mod.forward_global_f32
    forward = getattr(mod, 'forward_qk8_f32', None) if qk8 else reference
    if not callable(forward):
        raise ValueError('QK8 requires a native forward_qk8_f32 kernel')
    for start in range(0, len(x), 128):
        end = min(start + 128, len(x))
        pos = start
        while end - pos >= 64:
            forward(engine, x[pos:pos + 32], out[pos:pos + 32], standardize)
            pos += 32
        forward(engine, x[pos:end], out[pos:end], standardize)
        if verify and (qk8 or pos != start):
            ref = net.np.empty(end - start, dtype=net.np.float32)
            reference(engine, x[start:end], ref, standardize)
            if ref.tobytes() != out[start:end].tobytes():
                raise ArithmeticError(f'global logits differ in rows [{start}, {end})')
    return out
