"""Offline #552 specialization. No cross-batch state or approximate matches."""
from hashlib import sha256

DIGEST = '08097d8c291ca134ee90fbd186316e6d7720f5a86daf9a7aa1c13b81a538effb'

_HELPER = """
/* Only layer zero has identical per-token inputs before any attention.
 * Compare all hidden bytes (including position and type embeddings).
 * Reuse attn_out as scratch until the attention mix overwrites it. */
static void project_once(EngineF32 *e, const LayerF32 *ly, int n) {
    int ids[128 * T_TOKENS], count = 0;
    const size_t bytes = D_MODEL * sizeof(float);
    for (int r = 0; r < n; ++r) {
        const float *x = e->h + r * D_MODEL;
        if (r >= T_TOKENS && !memcmp(x, x - T_TOKENS * D_MODEL, bytes)) {
            ids[r] = ids[r - T_TOKENS];
        } else {
            ids[r] = count;
            memcpy(e->attn_out + count * D_MODEL, x, bytes);
            ++count;
        }
    }
    /* Preserve the large-matrix path, staying inside the original workspace. */
    int padded = (count + 15) & ~15;
    if (padded > n) padded = n;
    memset(e->attn_out + count * D_MODEL, 0, (padded - count) * bytes);
    ln_interleaved(e->attn_out, ly->ln1_w, ly->ln1_b, e->hn, padded);
    gemm_f32(0, padded, 3 * D_MODEL, D_MODEL, 1.0f, e->hn, D_MODEL,
             ly->qkv_wt, 3 * D_MODEL, 0.0f, e->qkv, 3 * D_MODEL);
    add_bias_f32(e->qkv, ly->qkv_b, count, 3 * D_MODEL);
    /* ids[r] <= r. Backward expansion cannot clobber a pending source. */
    for (int r = n - 1; r >= 0; --r) {
        if (ids[r] != r)
            memcpy(e->qkv + r * 3 * D_MODEL, e->qkv + ids[r] * 3 * D_MODEL, 3 * bytes);
    }
}

"""


def specialize(source):
    code = source.decode().replace('_vpto_v3_attention', '_vpto_v3_project')
    start = code.index('static void run_standardized_f32')
    norm = code.index('        ln_interleaved(e->h, ly->ln1', start)
    end = code.index('        for (int b = 0; b < B; ++b) {\n            const float *base = e->qkv', norm)
    dense = ''.join('    ' + line if line.strip() else line
                    for line in code[norm:end].splitlines(keepends=True))
    result = (code[:start] + _HELPER + code[start:norm] +
              '        if (l == 0 && B >= 2 && B <= 128) {\n'
              '            project_once(e, ly, N);\n'
              '        } else {\n' + dense + '        }\n' + code[end:]).encode()
    if sha256(result).hexdigest() != DIGEST:
        raise ValueError('unexpected projection source')
    return result
