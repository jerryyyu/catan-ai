/* Fused float32 forward pass for the encoder-v3 tiles transformer (scripts/tiles_value_v3.TilesValueNetV3).
 *
 * The arithmetic of src/catan_ai/_tiles_accel.c's float32 engine (same Apple Accelerate cblas_sgemm and vvexpf
 * calls, same NEON LayerNorm / bias / softmax loops, same order of operations), with the tokenizer layout taken at
 * engine creation instead of compiled in: the row width and the tile, player and global token widths follow from
 * the three gather indices (tidx [19 * tile_w], pidx [4 * player_w], gidx [global_w]), so the kernel serves any
 * tiles layout whose tokens are gathers of one standardized row (encoder v3 and its belief columns; it also
 * computes encoder v2 given v2's indices, which tests/test_tiles_accel_v3.py uses as a cross-check).
 * The model dimensions (d 128, 4 heads, MLP 256, 4 layers, 24 tokens) stay fixed, as in _tiles_accel.c.
 *
 * It lives outside src/catan_ai on purpose: checkpoints/planner_parameter.json pins the hash of every source there,
 * and the v2 kernel (_tiles_accel.c) and its binary must stay byte-identical. scripts/build_native.py builds this
 * file as catan_ai._tiles_accel_v3 and records tiles_v3_{source_sha256,binary,binary_sha256} in the manifest.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define HAS_ACCELERATE 1
#else
#define HAS_ACCELERATE 0
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#endif

#define N_TILES 19
#define N_PLAYERS 4
#define T_TOKENS 24
#define D_MODEL 128
#define HEADS 4
#define HD 32
#define FFN_W 256
#define LAYERS 4
#define LN_EPS_F32 1e-5f
#define MAX_WIDTH 65536

#define CAPSULE_F32 "catan_ai._tiles_accel_v3.EngineF32"

typedef struct {
    float ln1_w[D_MODEL], ln1_b[D_MODEL];
    float qkv_wt[D_MODEL * 3 * D_MODEL], qkv_b[3 * D_MODEL];
    float out_wt[D_MODEL * D_MODEL], out_b[D_MODEL];
    float ln2_w[D_MODEL], ln2_b[D_MODEL];
    float f1_wt[D_MODEL * FFN_W], f1_b[FFN_W];
    float f2_wt[FFN_W * D_MODEL], f2_b[D_MODEL];
} LayerF32;

typedef struct {
    int width, tile_w, player_w, global_w;
    int32_t *tidx, *pidx, *gidx;
    float *mean, *sd;
    float embed[T_TOKENS * D_MODEL];
    float *tile_wt, tile_b[D_MODEL];
    float *player_wt, player_b[D_MODEL];
    float *glob_wt, glob_b[D_MODEL];
    LayerF32 layers[LAYERS];
    float norm_w[D_MODEL], norm_b[D_MODEL];
    float head_w[D_MODEL], head_b;
    int cap_b;
    float *x_std, *tile_in, *player_in, *glob_in, *tile_proj, *player_proj, *glob_proj;
    float *h, *hn, *qkv, *scores, *attn_out, *ffn;
} EngineF32;

static void free_ws_f32(EngineF32 *e) {
    free(e->x_std); free(e->tile_in); free(e->player_in); free(e->glob_in);
    free(e->tile_proj); free(e->player_proj); free(e->glob_proj);
    free(e->h); free(e->hn); free(e->qkv); free(e->scores);
    free(e->attn_out); free(e->ffn);
    e->x_std = e->tile_in = e->player_in = e->glob_in = NULL;
    e->tile_proj = e->player_proj = e->glob_proj = NULL;
    e->h = e->hn = e->qkv = e->scores = e->attn_out = e->ffn = NULL;
    e->cap_b = 0;
}

static void free_engine(EngineF32 *e) {
    if (!e) return;
    free_ws_f32(e);
    free(e->tidx); free(e->pidx); free(e->gidx);
    free(e->mean); free(e->sd);
    free(e->tile_wt); free(e->player_wt); free(e->glob_wt);
    free(e);
}

static int ensure_ws_f32(EngineF32 *e, int B) {
    if (B <= e->cap_b) return 0;
    free_ws_f32(e);
    int cap = B < 16 ? 16 : B;
    size_t n_tok = (size_t)cap * T_TOKENS;
    e->x_std = (float *)malloc((size_t)cap * e->width * sizeof(float));
    e->tile_in = (float *)malloc((size_t)cap * N_TILES * e->tile_w * sizeof(float));
    e->player_in = (float *)malloc((size_t)cap * N_PLAYERS * e->player_w * sizeof(float));
    e->glob_in = (float *)malloc((size_t)cap * e->global_w * sizeof(float));
    e->tile_proj = (float *)malloc((size_t)cap * N_TILES * D_MODEL * sizeof(float));
    e->player_proj = (float *)malloc((size_t)cap * N_PLAYERS * D_MODEL * sizeof(float));
    e->glob_proj = (float *)malloc((size_t)cap * D_MODEL * sizeof(float));
    e->h = (float *)malloc(n_tok * D_MODEL * sizeof(float));
    e->hn = (float *)malloc(n_tok * D_MODEL * sizeof(float));
    e->qkv = (float *)malloc(n_tok * 3 * D_MODEL * sizeof(float));
    e->scores = (float *)malloc((size_t)cap * HEADS * T_TOKENS * T_TOKENS * sizeof(float));
    e->attn_out = (float *)malloc(n_tok * D_MODEL * sizeof(float));
    e->ffn = (float *)malloc(n_tok * FFN_W * sizeof(float));
    if (!e->x_std || !e->tile_in || !e->player_in || !e->glob_in ||
        !e->tile_proj || !e->player_proj || !e->glob_proj ||
        !e->h || !e->hn || !e->qkv || !e->scores || !e->attn_out || !e->ffn) {
        free_ws_f32(e);
        PyErr_NoMemory();
        return -1;
    }
    e->cap_b = cap;
    return 0;
}

static void destroy_f32(PyObject *cap) {
    free_engine((EngineF32 *)PyCapsule_GetPointer(cap, CAPSULE_F32));
}

static int copy_buf_bytes(PyObject *obj, void *dst, Py_ssize_t expected_bytes, const char *name) {
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS) < 0) {
        return -1;
    }
    if (view.len != expected_bytes) {
        PyBuffer_Release(&view);
        PyErr_Format(PyExc_ValueError, "%s byte size mismatch: got %zd, expected %zd",
                     name, view.len, expected_bytes);
        return -1;
    }
    memcpy(dst, view.buf, (size_t)expected_bytes);
    PyBuffer_Release(&view);
    return 0;
}

/* Length in items of a C-contiguous buffer of items of ``itemsize`` bytes, or -1 with an exception set. */
static Py_ssize_t buf_items(PyObject *obj, Py_ssize_t itemsize, const char *name) {
    Py_buffer view;
    if (PyObject_GetBuffer(obj, &view, PyBUF_C_CONTIGUOUS) < 0) return -1;
    Py_ssize_t len = view.len;
    PyBuffer_Release(&view);
    if (len % itemsize != 0) {
        PyErr_Format(PyExc_ValueError, "%s byte size %zd is not a multiple of %zd", name, len, itemsize);
        return -1;
    }
    return len / itemsize;
}

/* malloc'd copy of a buffer of exactly ``items`` items of ``itemsize`` bytes, or NULL with an exception set. */
static void *dup_buf(PyObject *obj, Py_ssize_t items, Py_ssize_t itemsize, const char *name) {
    void *dst = malloc((size_t)(items * itemsize));
    if (!dst) { PyErr_NoMemory(); return NULL; }
    if (copy_buf_bytes(obj, dst, items * itemsize, name) < 0) { free(dst); return NULL; }
    return dst;
}

static inline void gemm_f32(int trans_b, int M, int N, int K, float alpha,
                            const float *A, int lda, const float *B, int ldb,
                            float beta, float *C, int ldc) {
#if HAS_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int i = 0; i < M; ++i) {
        float *ci = C + (size_t)i * ldc;
        const float *ai = A + (size_t)i * lda;
        if (beta == 0.0f) {
            for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        } else if (beta != 1.0f) {
            for (int j = 0; j < N; ++j) ci[j] *= beta;
        }
        if (!trans_b) {
            for (int k = 0; k < K; ++k) {
                float a = alpha * ai[k];
                const float *bk = B + (size_t)k * ldb;
                for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
            }
        } else {
            for (int j = 0; j < N; ++j) {
                const float *bj = B + (size_t)j * ldb;
                float s = 0.0f;
                for (int k = 0; k < K; ++k) s += ai[k] * bj[k];
                ci[j] += alpha * s;
            }
        }
    }
#endif
}

static inline void ln_f32(const float *restrict x, const float *restrict w,
                          const float *restrict b, float *restrict y, int rows) {
    const float invD = 1.0f / (float)D_MODEL;
    for (int r = 0; r < rows; ++r) {
        const float *xr = x + (size_t)r * D_MODEL;
        float *yr = y + (size_t)r * D_MODEL;
#if HAS_NEON
        float32x4_t sv = vdupq_n_f32(0.0f);
        for (int j = 0; j < D_MODEL; j += 4) sv = vaddq_f32(sv, vld1q_f32(xr + j));
        float mu = vaddvq_f32(sv) * invD;
        float32x4_t muv = vdupq_n_f32(mu);
        float32x4_t vv = vdupq_n_f32(0.0f);
        for (int j = 0; j < D_MODEL; j += 4) {
            float32x4_t dv = vsubq_f32(vld1q_f32(xr + j), muv);
            vv = vfmaq_f32(vv, dv, dv);
        }
        float inv = 1.0f / sqrtf(vaddvq_f32(vv) * invD + LN_EPS_F32);
        float32x4_t invv = vdupq_n_f32(inv);
        for (int j = 0; j < D_MODEL; j += 4) {
            float32x4_t dv = vsubq_f32(vld1q_f32(xr + j), muv);
            float32x4_t sc = vmulq_f32(invv, vld1q_f32(w + j));
            vst1q_f32(yr + j, vfmaq_f32(vld1q_f32(b + j), dv, sc));
        }
#else
        float mu = 0.0f;
        for (int j = 0; j < D_MODEL; ++j) mu += xr[j];
        mu *= invD;
        float var = 0.0f;
        for (int j = 0; j < D_MODEL; ++j) { float d = xr[j] - mu; var += d * d; }
        float inv = 1.0f / sqrtf(var * invD + LN_EPS_F32);
        for (int j = 0; j < D_MODEL; ++j) yr[j] = (xr[j] - mu) * inv * w[j] + b[j];
#endif
    }
}

static inline void add_bias_f32(float *restrict x, const float *restrict b, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float *xr = x + (size_t)r * cols;
#if HAS_NEON
        for (int j = 0; j < cols; j += 4) {
            vst1q_f32(xr + j, vaddq_f32(vld1q_f32(xr + j), vld1q_f32(b + j)));
        }
#else
        for (int j = 0; j < cols; ++j) xr[j] += b[j];
#endif
    }
}

static inline void bias_relu_f32(float *restrict x, const float *restrict b, int rows, int cols) {
#if HAS_NEON
    float32x4_t zero = vdupq_n_f32(0.0f);
#endif
    for (int r = 0; r < rows; ++r) {
        float *xr = x + (size_t)r * cols;
#if HAS_NEON
        for (int j = 0; j < cols; j += 4) {
            float32x4_t v = vaddq_f32(vld1q_f32(xr + j), vld1q_f32(b + j));
            vst1q_f32(xr + j, vmaxq_f32(v, zero));
        }
#else
        for (int j = 0; j < cols; ++j) {
            float v = xr[j] + b[j];
            xr[j] = v > 0.0f ? v : 0.0f;
        }
#endif
    }
}

static void run_standardized_f32(EngineF32 *e, const float *x_std, int B, float *out, int global_only) {
    const int W = e->width, TW = e->tile_w, PW = e->player_w, GW = e->global_w;
    int N = B * T_TOKENS;
    /* Tokenize: gather every token's columns into contiguous tile_in, player_in, glob_in. */
    for (int b = 0; b < B; ++b) {
        const float *xb = x_std + (size_t)b * W;
        float *ti = e->tile_in + (size_t)b * N_TILES * TW;
        for (int k = 0; k < N_TILES * TW; ++k) ti[k] = xb[e->tidx[k]];
        float *pi = e->player_in + (size_t)b * N_PLAYERS * PW;
        for (int k = 0; k < N_PLAYERS * PW; ++k) pi[k] = xb[e->pidx[k]];
        float *gi = e->glob_in + (size_t)b * GW;
        for (int k = 0; k < GW; ++k) gi[k] = xb[e->gidx[k]];
    }

    gemm_f32(0, B * N_TILES, D_MODEL, TW, 1.0f, e->tile_in, TW, e->tile_wt, D_MODEL, 0.0f, e->tile_proj, D_MODEL);
    add_bias_f32(e->tile_proj, e->tile_b, B * N_TILES, D_MODEL);
    gemm_f32(0, B * N_PLAYERS, D_MODEL, PW, 1.0f, e->player_in, PW, e->player_wt, D_MODEL, 0.0f, e->player_proj, D_MODEL);
    add_bias_f32(e->player_proj, e->player_b, B * N_PLAYERS, D_MODEL);
    gemm_f32(0, B, D_MODEL, GW, 1.0f, e->glob_in, GW, e->glob_wt, D_MODEL, 0.0f, e->glob_proj, D_MODEL);
    add_bias_f32(e->glob_proj, e->glob_b, B, D_MODEL);

    for (int b = 0; b < B; ++b) {
        float *hb = e->h + (size_t)b * T_TOKENS * D_MODEL;
        memcpy(hb, e->tile_proj + (size_t)b * N_TILES * D_MODEL, N_TILES * D_MODEL * sizeof(float));
        memcpy(hb + N_TILES * D_MODEL, e->player_proj + (size_t)b * N_PLAYERS * D_MODEL, N_PLAYERS * D_MODEL * sizeof(float));
        memcpy(hb + (N_TILES + N_PLAYERS) * D_MODEL, e->glob_proj + (size_t)b * D_MODEL, D_MODEL * sizeof(float));
#if HAS_NEON
        for (int j = 0; j < T_TOKENS * D_MODEL; j += 4) {
            vst1q_f32(hb + j, vaddq_f32(vld1q_f32(hb + j), vld1q_f32(e->embed + j)));
        }
#else
        for (int j = 0; j < T_TOKENS * D_MODEL; ++j) hb[j] += e->embed[j];
#endif
    }

    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    int total_scores = B * HEADS * T_TOKENS * T_TOKENS;
    for (int l = 0; l < LAYERS; ++l) {
        const LayerF32 *ly = &e->layers[l];
        ln_f32(e->h, ly->ln1_w, ly->ln1_b, e->hn, N);
        gemm_f32(0, N, 3 * D_MODEL, D_MODEL, 1.0f, e->hn, D_MODEL, ly->qkv_wt, 3 * D_MODEL, 0.0f, e->qkv, 3 * D_MODEL);
        add_bias_f32(e->qkv, ly->qkv_b, N, 3 * D_MODEL);

        for (int b = 0; b < B; ++b) {
            const float *base = e->qkv + (size_t)b * T_TOKENS * 3 * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                float *sc = e->scores + ((size_t)b * HEADS + hd) * T_TOKENS * T_TOKENS;
                gemm_f32(1, T_TOKENS, T_TOKENS, HD, inv_sqrt_hd,
                         base + hd * HD, 3 * D_MODEL,
                         base + D_MODEL + hd * HD, 3 * D_MODEL,
                         0.0f, sc, T_TOKENS);
            }
        }
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            float *sr = e->scores + (size_t)r * T_TOKENS;
            float mx = sr[0];
            for (int j = 1; j < T_TOKENS; ++j) if (sr[j] > mx) mx = sr[j];
#if HAS_NEON
            float32x4_t mxv = vdupq_n_f32(mx);
            for (int j = 0; j < T_TOKENS; j += 4) vst1q_f32(sr + j, vsubq_f32(vld1q_f32(sr + j), mxv));
#else
            for (int j = 0; j < T_TOKENS; ++j) sr[j] -= mx;
#endif
        }
#if HAS_ACCELERATE
        vvexpf(e->scores, e->scores, &total_scores);
#else
        for (int i = 0; i < total_scores; ++i) e->scores[i] = expf(e->scores[i]);
#endif
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            float *sr = e->scores + (size_t)r * T_TOKENS;
#if HAS_NEON
            float32x4_t sv = vdupq_n_f32(0.0f);
            for (int j = 0; j < T_TOKENS; j += 4) sv = vaddq_f32(sv, vld1q_f32(sr + j));
            float32x4_t invv = vdupq_n_f32(1.0f / vaddvq_f32(sv));
            for (int j = 0; j < T_TOKENS; j += 4) vst1q_f32(sr + j, vmulq_f32(vld1q_f32(sr + j), invv));
#else
            float s = 0.0f;
            for (int j = 0; j < T_TOKENS; ++j) s += sr[j];
            float inv = 1.0f / s;
            for (int j = 0; j < T_TOKENS; ++j) sr[j] *= inv;
#endif
        }
        for (int b = 0; b < B; ++b) {
            const float *base = e->qkv + (size_t)b * T_TOKENS * 3 * D_MODEL;
            float *obase = e->attn_out + (size_t)b * T_TOKENS * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                const float *sc = e->scores + ((size_t)b * HEADS + hd) * T_TOKENS * T_TOKENS;
                gemm_f32(0, T_TOKENS, HD, T_TOKENS, 1.0f,
                         sc, T_TOKENS,
                         base + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                         0.0f, obase + hd * HD, D_MODEL);
            }
        }
        /* As catan_ai._tiles_accel.forward_global_f32 (#489): the head reads only the global token (23). After
         * the last attention mix, projection, residual, LayerNorm and FFN are independent by row, so keep the
         * attention GEMM shapes unchanged and compact the global rows to the front. Ascending copies cannot
         * overwrite a later source. Round up to a block of 16 initialized rows (always <= 24*B) to avoid the
         * small-matrix path for a single game; padded outputs are ignored. */
        if (global_only && l == LAYERS - 1) {
            for (int b = 0; b < B; ++b) {
                size_t src = ((size_t)b * T_TOKENS + T_TOKENS - 1) * D_MODEL;
                size_t dst = (size_t)b * D_MODEL;
                memcpy(e->h + dst, e->h + src, D_MODEL * sizeof(float));
                memcpy(e->attn_out + dst, e->attn_out + src, D_MODEL * sizeof(float));
            }
            N = ((B + 15) / 16) * 16;
        }
        add_bias_f32(e->h, ly->out_b, N, D_MODEL);
        gemm_f32(0, N, D_MODEL, D_MODEL, 1.0f, e->attn_out, D_MODEL, ly->out_wt, D_MODEL, 1.0f, e->h, D_MODEL);

        ln_f32(e->h, ly->ln2_w, ly->ln2_b, e->hn, N);
        gemm_f32(0, N, FFN_W, D_MODEL, 1.0f, e->hn, D_MODEL, ly->f1_wt, FFN_W, 0.0f, e->ffn, FFN_W);
        bias_relu_f32(e->ffn, ly->f1_b, N, FFN_W);
        add_bias_f32(e->h, ly->f2_b, N, D_MODEL);
        gemm_f32(0, N, D_MODEL, FFN_W, 1.0f, e->ffn, FFN_W, ly->f2_wt, D_MODEL, 1.0f, e->h, D_MODEL);
    }

    for (int b = 0; b < B; ++b) {
        size_t row = global_only ? (size_t)b : (size_t)b * T_TOKENS + (T_TOKENS - 1);
        const float *g_tok = e->h + row * D_MODEL;
        float normed[D_MODEL];
        ln_f32(g_tok, e->norm_w, e->norm_b, normed, 1);
        float acc = e->head_b;
        for (int j = 0; j < D_MODEL; ++j) acc += normed[j] * e->head_w[j];
        out[b] = acc;
    }
}

static int check_index(const int32_t *idx, Py_ssize_t n, int width, const char *name) {
    for (Py_ssize_t k = 0; k < n; ++k) {
        if (idx[k] < 0 || idx[k] >= width) {
            PyErr_Format(PyExc_ValueError, "%s index out of range", name);
            return -1;
        }
    }
    return 0;
}

/* create_f32(tidx, pidx, gidx, mean, sd, embed, tile_wt, tile_b, player_wt, player_b, glob_wt, glob_b,
 *            layers, norm_w, norm_b, head_w, head_b): index arrays int32, everything else float32. */
static PyObject *py_create_f32(PyObject *self, PyObject *args) {
    PyObject *tidx, *pidx, *gidx, *mean, *sd, *embed, *tile_wt, *tile_b, *player_wt, *player_b, *glob_wt, *glob_b;
    PyObject *layers_seq, *norm_w, *norm_b, *head_w, *head_b;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOOOO",
                          &tidx, &pidx, &gidx, &mean, &sd, &embed, &tile_wt, &tile_b,
                          &player_wt, &player_b, &glob_wt, &glob_b,
                          &layers_seq, &norm_w, &norm_b, &head_w, &head_b)) {
        return NULL;
    }
    if (!PySequence_Check(layers_seq) || PySequence_Size(layers_seq) != LAYERS) {
        PyErr_SetString(PyExc_ValueError, "layers must have length 4");
        return NULL;
    }
    Py_ssize_t nt = buf_items(tidx, sizeof(int32_t), "tidx");
    Py_ssize_t np_ = buf_items(pidx, sizeof(int32_t), "pidx");
    Py_ssize_t ng = buf_items(gidx, sizeof(int32_t), "gidx");
    Py_ssize_t nw = buf_items(mean, sizeof(float), "mean");
    if (nt < 0 || np_ < 0 || ng < 0 || nw < 0) return NULL;
    if (nt == 0 || nt % N_TILES || np_ == 0 || np_ % N_PLAYERS || ng == 0 || nw == 0 || nw > MAX_WIDTH
            || nt / N_TILES > MAX_WIDTH || np_ / N_PLAYERS > MAX_WIDTH || ng > MAX_WIDTH) {
        PyErr_SetString(PyExc_ValueError, "token layout: tidx [19 * w], pidx [4 * w], gidx [w], mean [width]");
        return NULL;
    }
    EngineF32 *e = (EngineF32 *)calloc(1, sizeof(EngineF32));
    if (!e) return PyErr_NoMemory();
    e->width = (int)nw;
    e->tile_w = (int)(nt / N_TILES);
    e->player_w = (int)(np_ / N_PLAYERS);
    e->global_w = (int)ng;
    Py_ssize_t fs = sizeof(float), is = sizeof(int32_t);
    if (!(e->tidx = dup_buf(tidx, nt, is, "tidx")) || !(e->pidx = dup_buf(pidx, np_, is, "pidx")) ||
        !(e->gidx = dup_buf(gidx, ng, is, "gidx")) || !(e->mean = dup_buf(mean, nw, fs, "mean")) ||
        !(e->sd = dup_buf(sd, nw, fs, "sd")) ||
        !(e->tile_wt = dup_buf(tile_wt, (Py_ssize_t)e->tile_w * D_MODEL, fs, "tile_wt")) ||
        !(e->player_wt = dup_buf(player_wt, (Py_ssize_t)e->player_w * D_MODEL, fs, "player_wt")) ||
        !(e->glob_wt = dup_buf(glob_wt, (Py_ssize_t)e->global_w * D_MODEL, fs, "glob_wt")) ||
        check_index(e->tidx, nt, e->width, "tidx") < 0 || check_index(e->pidx, np_, e->width, "pidx") < 0 ||
        check_index(e->gidx, ng, e->width, "gidx") < 0 ||
        copy_buf_bytes(embed, e->embed, sizeof(e->embed), "embed") < 0 ||
        copy_buf_bytes(tile_b, e->tile_b, sizeof(e->tile_b), "tile_b") < 0 ||
        copy_buf_bytes(player_b, e->player_b, sizeof(e->player_b), "player_b") < 0 ||
        copy_buf_bytes(glob_b, e->glob_b, sizeof(e->glob_b), "glob_b") < 0 ||
        copy_buf_bytes(norm_w, e->norm_w, sizeof(e->norm_w), "norm_w") < 0 ||
        copy_buf_bytes(norm_b, e->norm_b, sizeof(e->norm_b), "norm_b") < 0 ||
        copy_buf_bytes(head_w, e->head_w, sizeof(e->head_w), "head_w") < 0 ||
        copy_buf_bytes(head_b, &e->head_b, sizeof(e->head_b), "head_b") < 0) {
        free_engine(e);
        return NULL;
    }
    for (int l = 0; l < LAYERS; ++l) {
        PyObject *tup = PySequence_GetItem(layers_seq, l);
        if (!tup) { free_engine(e); return NULL; }
        PyObject *o[12];
        int ok = PyArg_ParseTuple(tup, "OOOOOOOOOOOO",
                                  &o[0], &o[1], &o[2], &o[3], &o[4], &o[5],
                                  &o[6], &o[7], &o[8], &o[9], &o[10], &o[11]);
        if (ok) {
            LayerF32 *ly = &e->layers[l];
            ok = (copy_buf_bytes(o[0], ly->ln1_w, sizeof(ly->ln1_w), "ln1_w") == 0 &&
                  copy_buf_bytes(o[1], ly->ln1_b, sizeof(ly->ln1_b), "ln1_b") == 0 &&
                  copy_buf_bytes(o[2], ly->qkv_wt, sizeof(ly->qkv_wt), "qkv_wt") == 0 &&
                  copy_buf_bytes(o[3], ly->qkv_b, sizeof(ly->qkv_b), "qkv_b") == 0 &&
                  copy_buf_bytes(o[4], ly->out_wt, sizeof(ly->out_wt), "out_wt") == 0 &&
                  copy_buf_bytes(o[5], ly->out_b, sizeof(ly->out_b), "out_b") == 0 &&
                  copy_buf_bytes(o[6], ly->ln2_w, sizeof(ly->ln2_w), "ln2_w") == 0 &&
                  copy_buf_bytes(o[7], ly->ln2_b, sizeof(ly->ln2_b), "ln2_b") == 0 &&
                  copy_buf_bytes(o[8], ly->f1_wt, sizeof(ly->f1_wt), "f1_wt") == 0 &&
                  copy_buf_bytes(o[9], ly->f1_b, sizeof(ly->f1_b), "f1_b") == 0 &&
                  copy_buf_bytes(o[10], ly->f2_wt, sizeof(ly->f2_wt), "f2_wt") == 0 &&
                  copy_buf_bytes(o[11], ly->f2_b, sizeof(ly->f2_b), "f2_b") == 0);
        }
        Py_DECREF(tup);
        if (!ok) { free_engine(e); return NULL; }
    }
    PyObject *cap = PyCapsule_New(e, CAPSULE_F32, destroy_f32);
    if (!cap) free_engine(e);
    return cap;
}

static PyObject *forward_f32_impl(PyObject *args, int global_only) {
    PyObject *cap, *x_obj, *out_obj;
    int standardize = 1;
    if (!PyArg_ParseTuple(args, "OOO|p", &cap, &x_obj, &out_obj, &standardize)) return NULL;
    EngineF32 *e = (EngineF32 *)PyCapsule_GetPointer(cap, CAPSULE_F32);
    if (!e) return NULL;
    Py_buffer xv, ov;
    if (PyObject_GetBuffer(x_obj, &xv, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (PyObject_GetBuffer(out_obj, &ov, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&xv);
        return NULL;
    }
    Py_ssize_t row_bytes = (Py_ssize_t)e->width * (Py_ssize_t)sizeof(float);
    if (xv.len % row_bytes != 0) {
        PyBuffer_Release(&xv); PyBuffer_Release(&ov);
        PyErr_Format(PyExc_ValueError, "x must have shape (B, %d) float32", e->width);
        return NULL;
    }
    Py_ssize_t rows = xv.len / row_bytes;
    if (rows > INT_MAX / (T_TOKENS * FFN_W)) {
        PyBuffer_Release(&xv); PyBuffer_Release(&ov);
        PyErr_SetString(PyExc_ValueError, "tiles batch exceeds the native indexing limit");
        return NULL;
    }
    int B = (int)rows;
    if (ov.len != (Py_ssize_t)B * (Py_ssize_t)sizeof(float)) {
        PyBuffer_Release(&xv); PyBuffer_Release(&ov);
        PyErr_SetString(PyExc_ValueError, "out must have shape (B,) float32");
        return NULL;
    }
    if (B > 0) {
        if (ensure_ws_f32(e, B) < 0) {
            PyBuffer_Release(&xv); PyBuffer_Release(&ov);
            return NULL;
        }
        const float *xin = (const float *)xv.buf;
        if (standardize) {
            const int W = e->width;
            for (int b = 0; b < B; ++b) {
                const float *xr = xin + (size_t)b * W;
                float *yr = e->x_std + (size_t)b * W;
                for (int j = 0; j < W; ++j) yr[j] = (xr[j] - e->mean[j]) / e->sd[j];
            }
            run_standardized_f32(e, e->x_std, B, (float *)ov.buf, global_only);
        } else {
            run_standardized_f32(e, xin, B, (float *)ov.buf, global_only);
        }
    }
    PyBuffer_Release(&xv);
    PyBuffer_Release(&ov);
    Py_RETURN_NONE;
}

static PyObject *py_forward_f32(PyObject *self, PyObject *args) {
    return forward_f32_impl(args, 0);
}

static PyObject *py_forward_global_f32(PyObject *self, PyObject *args) {
    return forward_f32_impl(args, 1);
}

static PyObject *py_layout(PyObject *self, PyObject *args) {
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap)) return NULL;
    EngineF32 *e = (EngineF32 *)PyCapsule_GetPointer(cap, CAPSULE_F32);
    if (!e) return NULL;
    return Py_BuildValue("(iiii)", e->width, e->tile_w, e->player_w, e->global_w);
}

static PyMethodDef methods[] = {
    {"create_f32", py_create_f32, METH_VARARGS, "Create a reusable float32 tiles engine for a gathered token layout."},
    {"forward_f32", py_forward_f32, METH_VARARGS, "Run the fused float32 forward pass on (B, width) rows."},
    {"forward_global_f32", py_forward_global_f32, METH_VARARGS,
     "forward_f32 with the last layer's projection and FFN on the global token only (byte-identical outputs)."},
    {"layout", py_layout, METH_VARARGS, "(width, tile_w, player_w, global_w) of an engine."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_tiles_accel_v3",
    "Native C + Apple Accelerate float32 forward pass for the encoder-v3 tiles transformer.",
    -1,
    methods
};

PyMODINIT_FUNC PyInit__tiles_accel_v3(void) {
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    PyObject *flag = PyBool_FromLong(HAS_ACCELERATE);
    if (!flag || PyModule_AddObject(m, "HAS_ACCELERATE", flag) < 0) {
        Py_XDECREF(flag);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
