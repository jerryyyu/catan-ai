"""Offline CPU probe for scripts.tiles_v3.make_net_v3 frozen search features."""
import numpy as np


def final_pool(trunk, x, chunk=512):
    """Return pooled float16 features without the unused final token outputs.

    Only for an unmodified, frozen TilesV3 and Trunk from search_head.
    Keep a separate cache and qualify byte parity for every runtime, model
    and batch shape. The last layer no longer uses the fused encoder kernel.
    """
    torch, net = trunk.torch, trunk.net
    if trunk.encoder != 'v3' or type(net).__name__ != 'TilesV3' or str(trunk.device) != 'cpu':
        raise ValueError('expected a CPU TilesV3 trunk')
    if any(m.training for m in net.modules()) or any(
            p.requires_grad or p.dtype != torch.float32 or p.device.type != 'cpu' for p in net.parameters()):
        raise ValueError('expected frozen float32 eval mode')
    if chunk <= 0:
        raise ValueError('expected a positive chunk')
    layers = net.encoder.layers
    last = layers[-1]
    if not last.norm_first or not last.self_attn.batch_first or net.encoder.norm is not None:
        raise ValueError('unexpected encoder layout')
    out = np.empty((len(x), trunk.d), np.float16)
    with torch.no_grad():
        for start in range(0, len(x), chunk):
            xb = torch.from_numpy(np.asarray(x[start:start + chunk], np.float32))
            xb = (xb - trunk.mean) / trunk.sd
            h = torch.cat([net.tile(xb[:, net.tidx]), net.player(xb[:, net.pidx]),
                           net.glob(xb[:, net.gidx]).unsqueeze(1)], 1) + net.pos + net.kind[net.types]
            for i in range(len(layers) - 1):
                h = layers[i](h)
            # Attention still sees all 24 tokens. After it, all operations
            # are token-local and only the global token reaches the head.
            z = last.norm1(h)
            attention = last.self_attn(z, z, z, need_weights=False)[0]
            g = h[:, -1] + attention[:, -1]
            g = g + last.linear2(last.activation(last.linear1(last.norm2(g))))
            out[start:start + chunk] = net.norm(g).numpy()
            trunk._pooled = None  # search_head's norm hook holds the last batch
            del h, z, attention
    return out
