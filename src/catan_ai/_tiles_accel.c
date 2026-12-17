/* Fused native forward pass for catan_ai.tiles_value.TilesValueNet.
 *
 * Uses Apple Accelerate (cblas_sgemm / cblas_dgemm + vForce vvexpf / vvexp) and
 * ARM64 NEON when built on macOS, with a portable C fallback on other platforms
 * (where TilesValueNet keeps its NumPy BLAS path by default). Uses only the
 * standard CPython buffer protocol (no NumPy C header build dependency).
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
#define TOKEN_W 116
#define PLAYER_W 27
#define GLOBAL_W 20
#define P0 1196
#define G0 1304
#define WIDTH 1324
#define D_MODEL 128
#define HEADS 4
#define HD 32
#define FFN_W 256
#define LAYERS 4
#define LN_EPS_F64 1e-5
#define LN_EPS_F32 1e-5f

#define CAPSULE_F32 "catan_ai._tiles_accel.EngineF32"
#define CAPSULE_F64 "catan_ai._tiles_accel.EngineF64"

typedef struct {
    float ln1_w[D_MODEL], ln1_b[D_MODEL];
    float qkv_wt[D_MODEL * 3 * D_MODEL], qkv_b[3 * D_MODEL];
    float out_wt[D_MODEL * D_MODEL], out_b[D_MODEL];
    float ln2_w[D_MODEL], ln2_b[D_MODEL];
    float f1_wt[D_MODEL * FFN_W], f1_b[FFN_W];
    float f2_wt[FFN_W * D_MODEL], f2_b[D_MODEL];
} LayerF32;

typedef struct {
    int32_t tidx[N_TILES * TOKEN_W];
    float mean[WIDTH], sd[WIDTH];
    float embed[T_TOKENS * D_MODEL];
    float tile_wt[TOKEN_W * D_MODEL], tile_b[D_MODEL];
    float player_wt[PLAYER_W * D_MODEL], player_b[D_MODEL];
    float glob_wt[GLOBAL_W * D_MODEL], glob_b[D_MODEL];
    LayerF32 layers[LAYERS];
    float norm_w[D_MODEL], norm_b[D_MODEL];
    float head_w[D_MODEL], head_b;
    /* Reusable workspace grown lazily to cap_b batches. */
    int cap_b;
    float *x_std;
    float *tile_in;
    float *player_in;
    float *glob_in;
    float *tile_proj;
    float *player_proj;
    float *glob_proj;
    float *h;
    float *hn;
    float *qkv;
    float *scores;
    float *attn_out;
    float *ffn;
} EngineF32;

typedef struct {
    double ln1_w[D_MODEL], ln1_b[D_MODEL];
    double qkv_wt[D_MODEL * 3 * D_MODEL], qkv_b[3 * D_MODEL];
    double out_wt[D_MODEL * D_MODEL], out_b[D_MODEL];
    double ln2_w[D_MODEL], ln2_b[D_MODEL];
    double f1_wt[D_MODEL * FFN_W], f1_b[FFN_W];
    double f2_wt[FFN_W * D_MODEL], f2_b[D_MODEL];
} LayerF64;

typedef struct {
    int32_t tidx[N_TILES * TOKEN_W];
    double mean[WIDTH], sd[WIDTH];
    double embed[T_TOKENS * D_MODEL];
    double tile_wt[TOKEN_W * D_MODEL], tile_b[D_MODEL];
    double player_wt[PLAYER_W * D_MODEL], player_b[D_MODEL];
    double glob_wt[GLOBAL_W * D_MODEL], glob_b[D_MODEL];
    LayerF64 layers[LAYERS];
    double norm_w[D_MODEL], norm_b[D_MODEL];
    double head_w[D_MODEL], head_b;
    int cap_b;
    double *x_std;
    double *tile_in;
    double *player_in;
    double *glob_in;
    double *tile_proj;
    double *player_proj;
    double *glob_proj;
    double *h;
    double *hn;
    double *qkv;
    double *scores;
    double *attn_out;
    double *ffn;
} EngineF64;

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

static int ensure_ws_f32(EngineF32 *e, int B) {
    if (B <= e->cap_b) return 0;
    free_ws_f32(e);
    int cap = B < 16 ? 16 : B;
    size_t n_tok = (size_t)cap * T_TOKENS;
    e->x_std = (float *)malloc((size_t)cap * WIDTH * sizeof(float));
    e->tile_in = (float *)malloc((size_t)cap * N_TILES * TOKEN_W * sizeof(float));
    e->player_in = (float *)malloc((size_t)cap * N_PLAYERS * PLAYER_W * sizeof(float));
    e->glob_in = (float *)malloc((size_t)cap * GLOBAL_W * sizeof(float));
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

static void free_ws_f64(EngineF64 *e) {
    free(e->x_std); free(e->tile_in); free(e->player_in); free(e->glob_in);
    free(e->tile_proj); free(e->player_proj); free(e->glob_proj);
    free(e->h); free(e->hn); free(e->qkv); free(e->scores);
    free(e->attn_out); free(e->ffn);
    e->x_std = e->tile_in = e->player_in = e->glob_in = NULL;
    e->tile_proj = e->player_proj = e->glob_proj = NULL;
    e->h = e->hn = e->qkv = e->scores = e->attn_out = e->ffn = NULL;
    e->cap_b = 0;
}

static int ensure_ws_f64(EngineF64 *e, int B) {
    if (B <= e->cap_b) return 0;
    free_ws_f64(e);
    int cap = B < 16 ? 16 : B;
    size_t n_tok = (size_t)cap * T_TOKENS;
    e->x_std = (double *)malloc((size_t)cap * WIDTH * sizeof(double));
    e->tile_in = (double *)malloc((size_t)cap * N_TILES * TOKEN_W * sizeof(double));
    e->player_in = (double *)malloc((size_t)cap * N_PLAYERS * PLAYER_W * sizeof(double));
    e->glob_in = (double *)malloc((size_t)cap * GLOBAL_W * sizeof(double));
    e->tile_proj = (double *)malloc((size_t)cap * N_TILES * D_MODEL * sizeof(double));
    e->player_proj = (double *)malloc((size_t)cap * N_PLAYERS * D_MODEL * sizeof(double));
    e->glob_proj = (double *)malloc((size_t)cap * D_MODEL * sizeof(double));
    e->h = (double *)malloc(n_tok * D_MODEL * sizeof(double));
    e->hn = (double *)malloc(n_tok * D_MODEL * sizeof(double));
    e->qkv = (double *)malloc(n_tok * 3 * D_MODEL * sizeof(double));
    e->scores = (double *)malloc((size_t)cap * HEADS * T_TOKENS * T_TOKENS * sizeof(double));
    e->attn_out = (double *)malloc(n_tok * D_MODEL * sizeof(double));
    e->ffn = (double *)malloc(n_tok * FFN_W * sizeof(double));
    if (!e->x_std || !e->tile_in || !e->player_in || !e->glob_in ||
        !e->tile_proj || !e->player_proj || !e->glob_proj ||
        !e->h || !e->hn || !e->qkv || !e->scores || !e->attn_out || !e->ffn) {
        free_ws_f64(e);
        PyErr_NoMemory();
        return -1;
    }
    e->cap_b = cap;
    return 0;
}

static void destroy_f32(PyObject *cap) {
    EngineF32 *e = (EngineF32 *)PyCapsule_GetPointer(cap, CAPSULE_F32);
    if (e) { free_ws_f32(e); free(e); }
}

static void destroy_f64(PyObject *cap) {
    EngineF64 *e = (EngineF64 *)PyCapsule_GetPointer(cap, CAPSULE_F64);
    if (e) { free_ws_f64(e); free(e); }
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

static inline void gemm_f64(int trans_b, int M, int N, int K, double alpha,
                            const double *A, int lda, const double *B, int ldb,
                            double beta, double *C, int ldc) {
#if HAS_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int i = 0; i < M; ++i) {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        if (beta == 0.0) {
            for (int j = 0; j < N; ++j) ci[j] = 0.0;
        } else if (beta != 1.0) {
            for (int j = 0; j < N; ++j) ci[j] *= beta;
        }
        if (!trans_b) {
            for (int k = 0; k < K; ++k) {
                double a = alpha * ai[k];
                const double *bk = B + (size_t)k * ldb;
                for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
            }
        } else {
            for (int j = 0; j < N; ++j) {
                const double *bj = B + (size_t)j * ldb;
                double s = 0.0;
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

/* Independent rows hide latency in the sum and variance reductions.
 * Keep exactly the original lane order and FMA sequence within each row.
 * Only used for hidden states, never for the single-row output norm. */
static inline void ln_interleaved(const float *restrict x, const float *restrict w,
                                  const float *restrict b, float *restrict y, int rows) {
#if HAS_NEON
    const float invD = 1.0f / (float)D_MODEL;
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float *base = x + (size_t)r * D_MODEL;
        float *out = y + (size_t)r * D_MODEL;
        float32x4_t sum[4] = {0}, var[4] = {0}, mu[4], inv[4];
        for (int j = 0; j < D_MODEL; j += 4) {
            for (int i = 0; i < 4; ++i)
                sum[i] = vaddq_f32(sum[i], vld1q_f32(base + i * D_MODEL + j));
        }
        for (int i = 0; i < 4; ++i)
            mu[i] = vdupq_n_f32(vaddvq_f32(sum[i]) * invD);
        for (int j = 0; j < D_MODEL; j += 4) {
            for (int i = 0; i < 4; ++i) {
                float32x4_t d = vsubq_f32(vld1q_f32(base + i * D_MODEL + j), mu[i]);
                var[i] = vfmaq_f32(var[i], d, d);
            }
        }
        for (int i = 0; i < 4; ++i)
            inv[i] = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(var[i]) * invD + LN_EPS_F32));
        for (int j = 0; j < D_MODEL; j += 4) {
            float32x4_t weight = vld1q_f32(w + j), bias = vld1q_f32(b + j);
            for (int i = 0; i < 4; ++i) {
                int k = i * D_MODEL + j;
                float32x4_t d = vsubq_f32(vld1q_f32(base + k), mu[i]);
                vst1q_f32(out + k, vfmaq_f32(bias, d, vmulq_f32(inv[i], weight)));
            }
        }
    }
    if (r < rows)
        ln_f32(x + (size_t)r * D_MODEL, w, b, y + (size_t)r * D_MODEL, rows - r);
#else
    ln_f32(x, w, b, y, rows);
#endif
}

static inline void ln_f64(const double *restrict x, const double *restrict w,
                          const double *restrict b, double *restrict y, int rows) {
    const double invD = 1.0 / (double)D_MODEL;
    for (int r = 0; r < rows; ++r) {
        const double *xr = x + (size_t)r * D_MODEL;
        double *yr = y + (size_t)r * D_MODEL;
        double mu = 0.0;
        for (int j = 0; j < D_MODEL; ++j) mu += xr[j];
        mu *= invD;
        double var = 0.0;
        for (int j = 0; j < D_MODEL; ++j) { double d = xr[j] - mu; var += d * d; }
        double inv = 1.0 / sqrt(var * invD + LN_EPS_F64);
        for (int j = 0; j < D_MODEL; ++j) yr[j] = (xr[j] - mu) * inv * w[j] + b[j];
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

/* Each tile is independent until the first attention operation. Gather
 * distinct standardized inputs before projection. Compare only within the
 * same position (same embedding) and the same native call. Player and global
 * tokens are always computed. Nothing is retained between batches. */
static void packed_first(EngineF32 *e, const float *x, int B) {
    const LayerF32 *ly = &e->layers[0];
    int recent[N_TILES], index[128 * N_TILES], source[128 * T_TOKENS];
    int used = 0;
    const size_t bytes = TOKEN_W * sizeof(float);
    for (int b = 0; b < B; ++b) {
        const float *row = x + b * WIDTH;
        for (int t = 0; t < N_TILES; ++t) {
            float *dst = e->tile_in + used * TOKEN_W;
            const int32_t *idx = e->tidx + t * TOKEN_W;
            for (int j = 0; j < TOKEN_W; ++j) dst[j] = row[idx[j]];
            int pos = used;
            if (b && !memcmp(dst, e->tile_in + recent[t] * TOKEN_W, bytes))
                pos = recent[t];
            else if (b && recent[t] != t && !memcmp(dst, e->tile_in + t * TOKEN_W, bytes))
                pos = t;
            if (pos == used) recent[t] = used++;
            index[b * N_TILES + t] = pos;
        }
        memcpy(e->player_in + b * N_PLAYERS * PLAYER_W, row + P0, N_PLAYERS * PLAYER_W * sizeof(float));
        memcpy(e->glob_in + b * GLOBAL_W, row + G0, GLOBAL_W * sizeof(float));
    }

    gemm_f32(0, used, D_MODEL, TOKEN_W, 1, e->tile_in, TOKEN_W, e->tile_wt, D_MODEL, 0, e->tile_proj, D_MODEL);
    add_bias_f32(e->tile_proj, e->tile_b, used, D_MODEL);
    gemm_f32(0, B * N_PLAYERS, D_MODEL, PLAYER_W, 1, e->player_in, PLAYER_W,
             e->player_wt, D_MODEL, 0, e->player_proj, D_MODEL);
    add_bias_f32(e->player_proj, e->player_b, B * N_PLAYERS, D_MODEL);
    gemm_f32(0, B, D_MODEL, GLOBAL_W, 1, e->glob_in, GLOBAL_W, e->glob_wt, D_MODEL, 0, e->glob_proj, D_MODEL);
    add_bias_f32(e->glob_proj, e->glob_b, B, D_MODEL);

    int packed[128 * N_TILES], count = 0, next = 0;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T_TOKENS; ++t) {
            int i = b * T_TOKENS + t;
            const float *proj;
            if (t < N_TILES) {
                int k = index[b * N_TILES + t];
                if (k < next) {
                    source[i] = packed[k];
                    continue;
                }
                packed[next++] = count;
                proj = e->tile_proj + k * D_MODEL;
            } else if (t < T_TOKENS - 1) {
                proj = e->player_proj + (b * N_PLAYERS + t - N_TILES) * D_MODEL;
            } else {
                proj = e->glob_proj + b * D_MODEL;
            }
            for (int j = 0; j < D_MODEL; ++j)
                e->h[count * D_MODEL + j] = proj[j] + e->embed[t * D_MODEL + j];
            source[i] = count++;
        }
    }
    ln_interleaved(e->h, ly->ln1_w, ly->ln1_b, e->hn, count);
    const int width = 3 * D_MODEL;
    gemm_f32(0, count, width, D_MODEL, 1, e->hn, D_MODEL, ly->qkv_wt, width, 0, e->qkv, width);
    add_bias_f32(e->qkv, ly->qkv_b, count, width);
    /* First occurrence order guarantees source[i] <= i. Expand backwards
     * before attention so every residual and QKV block has its original index. */
    for (int i = B * T_TOKENS - 1; i >= 0; --i) {
        if (source[i] == i) continue;
        memcpy(e->h + i * D_MODEL, e->h + source[i] * D_MODEL, D_MODEL * sizeof(float));
        memcpy(e->qkv + i * width, e->qkv + source[i] * width, width * sizeof(float));
    }
}

static void project_f32(EngineF32 *e, const float *x_std, int B) {
    /* Tokenize into contiguous tile_in, player_in, glob_in */
    for (int b = 0; b < B; ++b) {
        const float *xb = x_std + (size_t)b * WIDTH;
        float *ti = e->tile_in + (size_t)b * N_TILES * TOKEN_W;
        for (int k = 0; k < N_TILES * TOKEN_W; ++k) {
            ti[k] = xb[e->tidx[k]];
        }
        memcpy(e->player_in + (size_t)b * N_PLAYERS * PLAYER_W, xb + P0, N_PLAYERS * PLAYER_W * sizeof(float));
        memcpy(e->glob_in + (size_t)b * GLOBAL_W, xb + G0, GLOBAL_W * sizeof(float));
    }

    gemm_f32(0, B * N_TILES, D_MODEL, TOKEN_W, 1.0f, e->tile_in, TOKEN_W, e->tile_wt, D_MODEL, 0.0f, e->tile_proj, D_MODEL);
    add_bias_f32(e->tile_proj, e->tile_b, B * N_TILES, D_MODEL);
    gemm_f32(0, B * N_PLAYERS, D_MODEL, PLAYER_W, 1.0f, e->player_in, PLAYER_W, e->player_wt, D_MODEL, 0.0f, e->player_proj, D_MODEL);
    add_bias_f32(e->player_proj, e->player_b, B * N_PLAYERS, D_MODEL);
    gemm_f32(0, B, D_MODEL, GLOBAL_W, 1.0f, e->glob_in, GLOBAL_W, e->glob_wt, D_MODEL, 0.0f, e->glob_proj, D_MODEL);
    add_bias_f32(e->glob_proj, e->glob_b, B, D_MODEL);

    /* Pack [tile, player, glob] + embed into h [B, 24, 128] */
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
}

#if HAS_NEON && HAS_ACCELERATE
/* Offline only. Pack four consecutive keys into each vector, then compute
 * eight queries x eight keys. Each lane follows one score from channel 0
 * through 31 with the same ordered FMAs and final scale as Apple SGEMM.
 * Only full QKV rows have this stride. The final layer keeps its own path. */
_Static_assert(T_TOKENS == 24 && HD == 32, "QK8 assumes 24 tokens and 32 channels");
static inline void qk8(const float *q, const float *k, float *out, float scale) {
    const int stride = 3 * D_MODEL;
    _Alignas(64) float keys[T_TOKENS * HD];
    for (int j = 0; j < T_TOKENS; j += 4) {
        for (int z = 0; z < HD; z += 4) {
            float32x4x4_t v;
            for (int t = 0; t < 4; ++t)
                v.val[t] = vld1q_f32(k + (j+t) * stride + z);
            vst4q_f32(keys + j * HD + z * 4, v);
        }
    }
    for (int i = 0; i < T_TOKENS; i += 8) {
        for (int j = 0; j < T_TOKENS; j += 8) {
            float32x4_t c[8][2] = {0};
            for (int z = 0; z < HD; z += 4) {
                float32x4_t x[8];
                for (int t = 0; t < 8; ++t)
                    x[t] = vld1q_f32(q + (i+t) * stride + z);
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const float *p = keys + j * HD + (z+r) * 4;
                    float32x4_t a = vld1q_f32(p), b = vld1q_f32(p + 4 * HD);
                    #pragma clang loop unroll(full)
                    for (int t = 0; t < 8; ++t) {
                        c[t][0] = vfmaq_n_f32(c[t][0], a, x[t][r]);
                        c[t][1] = vfmaq_n_f32(c[t][1], b, x[t][r]);
                    }
                }
            }
            for (int t = 0; t < 8; ++t)
                for (int u = 0; u < 2; ++u)
                    vst1q_f32(out + (i+t) * T_TOKENS + j + u * 4, vmulq_n_f32(c[t][u], scale));
        }
    }
}

static inline float max24(const float *s) {
    float32x4_t a = vmaxq_f32(vld1q_f32(s), vld1q_f32(s+4));
    float32x4_t b = vmaxq_f32(vld1q_f32(s+8), vld1q_f32(s+12));
    float32x4_t c = vmaxq_f32(vld1q_f32(s+16), vld1q_f32(s+20));
    return vmaxvq_f32(vmaxq_f32(a, vmaxq_f32(b, c)));
}
#endif

static void run_standardized_f32(EngineF32 *e, const float *x_std, int B, float *out, int global_only) {
    int N = B * T_TOKENS;
    int packed = global_only >= 4 && B >= 16 && B <= 128;
    if (packed) packed_first(e, x_std, B);
    else project_f32(e, x_std, B);

    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    for (int l = 0; l < LAYERS; ++l) {
        const int one_query = global_only >= 2 && l == LAYERS - 1;
        const int stride = (one_query ? 2 : 3) * D_MODEL;
        const int rows = one_query ? 1 : T_TOKENS;
        int total_scores = B * HEADS * rows * T_TOKENS;
        const LayerF32 *ly = &e->layers[l];
        if (!packed || l)
            (global_only >= 3 ? ln_interleaved : ln_f32)(e->h, ly->ln1_w, ly->ln1_b, e->hn, N);
        if (one_query) {
            /* K and V still cover all tokens. Gather the last normalized
             * token of each sample before reusing hn for the Q projection.
             * Padding keeps Accelerate off its small-matrix path. */
            gemm_f32(0, N, 2 * D_MODEL, D_MODEL, 1.0f, e->hn, D_MODEL,
                     ly->qkv_wt + D_MODEL, 3 * D_MODEL, 0.0f, e->qkv, stride);
            int padded = ((B + 15) / 16) * 16;
            for (int b = 0; b < B; ++b) {
                size_t src = ((size_t)b * T_TOKENS + T_TOKENS - 1) * D_MODEL;
                memcpy(e->attn_out + (size_t)b * D_MODEL, e->hn + src, D_MODEL * sizeof(float));
            }
            memset(e->attn_out + (size_t)B * D_MODEL, 0, (size_t)(padded - B) * D_MODEL * sizeof(float));
            gemm_f32(0, padded, D_MODEL, D_MODEL, 1.0f, e->attn_out, D_MODEL,
                     ly->qkv_wt, 3 * D_MODEL, 0.0f, e->hn, D_MODEL);
            add_bias_f32(e->hn, ly->qkv_b, B, D_MODEL);
            add_bias_f32(e->qkv, ly->qkv_b + D_MODEL, N, stride);
        } else if (!packed || l) {
            gemm_f32(0, N, 3 * D_MODEL, D_MODEL, 1.0f, e->hn, D_MODEL,
                     ly->qkv_wt, 3 * D_MODEL, 0.0f, e->qkv, 3 * D_MODEL);
            add_bias_f32(e->qkv, ly->qkv_b, N, 3 * D_MODEL);
        }

        for (int b = 0; b < B; ++b) {
            const float *base = e->qkv + (size_t)b * T_TOKENS * stride;
            for (int hd = 0; hd < HEADS; ++hd) {
                float *sc = e->scores + ((size_t)b * HEADS + hd) * rows * T_TOKENS;
                if (one_query) {
                    /* A one-row SGEMM changes the reduction order on Apple
                     * Silicon. Accumulate each score in increasing channel
                     * order with a single rounding per multiply-add. */
                    const float *q = e->hn + (size_t)b * D_MODEL + hd * HD;
                    /* Eight independent accumulators hide the latency of
                     * a dependent FMA chain. Never reorder within one key. */
                    for (int j = 0; j < T_TOKENS; j += 8) {
                        float dot[8] = {0};
                        const float *keys = base + j * stride + hd * HD;
                        for (int z = 0; z < HD; ++z) {
                            for (int k = 0; k < 8; ++k)
                                dot[k] = fmaf(q[z], keys[k * stride + z], dot[k]);
                        }
                        for (int k = 0; k < 8; ++k) sc[j+k] = dot[k] * inv_sqrt_hd;
                    }
                    continue;
                }
#if HAS_NEON && HAS_ACCELERATE
                if (global_only == 5) {
                    qk8(base + hd * HD, base + D_MODEL + hd * HD, sc, inv_sqrt_hd);
                    continue;
                }
#endif
                gemm_f32(1, T_TOKENS, T_TOKENS, HD, inv_sqrt_hd,
                         base + hd * HD, 3 * D_MODEL,
                         base + D_MODEL + hd * HD, 3 * D_MODEL,
                         0.0f, sc, T_TOKENS);
            }
        }
        for (int r = 0; r < B * HEADS * rows; ++r) {
            float *sr = e->scores + (size_t)r * T_TOKENS;
            float mx;
#if HAS_NEON && HAS_ACCELERATE
            if (global_only == 5) mx = max24(sr);
            else
#endif
            {
                mx = sr[0];
                for (int j = 1; j < T_TOKENS; ++j) if (sr[j] > mx) mx = sr[j];
            }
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
        for (int r = 0; r < B * HEADS * rows; ++r) {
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
            const float *base = e->qkv + (size_t)b * T_TOKENS * stride;
            float *obase = e->attn_out + (size_t)b * T_TOKENS * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                const float *sc = e->scores + ((size_t)b * HEADS + hd) * rows * T_TOKENS;
                gemm_f32(0, rows, HD, T_TOKENS, 1.0f,
                         sc, T_TOKENS,
                         base + (stride - D_MODEL) + hd * HD, stride,
                         0.0f, obase + (T_TOKENS - rows) * D_MODEL + hd * HD, D_MODEL);
            }
        }
        /* The head reads only token 23. After the last attention mix,
         * projection, residual, LayerNorm and FFN are independent by row.
         * Only the separate query probe changes the attention shapes.
         * Ascending copies cannot overwrite a later source. Round up to
         * a block of 16 initialized rows (always <= 24*B) to avoid the
         * small-matrix path for a single game. Ignore padded outputs. */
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

        (global_only >= 3 ? ln_interleaved : ln_f32)(e->h, ly->ln2_w, ly->ln2_b, e->hn, N);
        gemm_f32(0, N, FFN_W, D_MODEL, 1.0f, e->hn, D_MODEL, ly->f1_wt, FFN_W, 0.0f, e->ffn, FFN_W);
        bias_relu_f32(e->ffn, ly->f1_b, N, FFN_W);
        add_bias_f32(e->h, ly->f2_b, N, D_MODEL);
        gemm_f32(0, N, D_MODEL, FFN_W, 1.0f, e->ffn, FFN_W, ly->f2_wt, D_MODEL, 1.0f, e->h, D_MODEL);
    }

    /* Final LayerNorm on global token (index T_TOKENS - 1 = 23) + linear head */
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

static void run_standardized_f64(EngineF64 *e, const double *x_std, int B, double *out) {
    int N = B * T_TOKENS;
    for (int b = 0; b < B; ++b) {
        const double *xb = x_std + (size_t)b * WIDTH;
        double *ti = e->tile_in + (size_t)b * N_TILES * TOKEN_W;
        for (int k = 0; k < N_TILES * TOKEN_W; ++k) {
            ti[k] = xb[e->tidx[k]];
        }
        memcpy(e->player_in + (size_t)b * N_PLAYERS * PLAYER_W, xb + P0, N_PLAYERS * PLAYER_W * sizeof(double));
        memcpy(e->glob_in + (size_t)b * GLOBAL_W, xb + G0, GLOBAL_W * sizeof(double));
    }

    gemm_f64(0, B * N_TILES, D_MODEL, TOKEN_W, 1.0, e->tile_in, TOKEN_W, e->tile_wt, D_MODEL, 0.0, e->tile_proj, D_MODEL);
    for (int r = 0; r < B * N_TILES; ++r) {
        double *p = e->tile_proj + (size_t)r * D_MODEL;
        for (int j = 0; j < D_MODEL; ++j) p[j] += e->tile_b[j];
    }
    gemm_f64(0, B * N_PLAYERS, D_MODEL, PLAYER_W, 1.0, e->player_in, PLAYER_W, e->player_wt, D_MODEL, 0.0, e->player_proj, D_MODEL);
    for (int r = 0; r < B * N_PLAYERS; ++r) {
        double *p = e->player_proj + (size_t)r * D_MODEL;
        for (int j = 0; j < D_MODEL; ++j) p[j] += e->player_b[j];
    }
    gemm_f64(0, B, D_MODEL, GLOBAL_W, 1.0, e->glob_in, GLOBAL_W, e->glob_wt, D_MODEL, 0.0, e->glob_proj, D_MODEL);
    for (int r = 0; r < B; ++r) {
        double *p = e->glob_proj + (size_t)r * D_MODEL;
        for (int j = 0; j < D_MODEL; ++j) p[j] += e->glob_b[j];
    }

    for (int b = 0; b < B; ++b) {
        double *hb = e->h + (size_t)b * T_TOKENS * D_MODEL;
        memcpy(hb, e->tile_proj + (size_t)b * N_TILES * D_MODEL, N_TILES * D_MODEL * sizeof(double));
        memcpy(hb + N_TILES * D_MODEL, e->player_proj + (size_t)b * N_PLAYERS * D_MODEL, N_PLAYERS * D_MODEL * sizeof(double));
        memcpy(hb + (N_TILES + N_PLAYERS) * D_MODEL, e->glob_proj + (size_t)b * D_MODEL, D_MODEL * sizeof(double));
        for (int j = 0; j < T_TOKENS * D_MODEL; ++j) hb[j] += e->embed[j];
    }

    const double inv_sqrt_hd = 1.0 / sqrt((double)HD);
    int total_scores = B * HEADS * T_TOKENS * T_TOKENS;
    for (int l = 0; l < LAYERS; ++l) {
        const LayerF64 *ly = &e->layers[l];
        ln_f64(e->h, ly->ln1_w, ly->ln1_b, e->hn, N);
        gemm_f64(0, N, 3 * D_MODEL, D_MODEL, 1.0, e->hn, D_MODEL, ly->qkv_wt, 3 * D_MODEL, 0.0, e->qkv, 3 * D_MODEL);
        for (int r = 0; r < N; ++r) {
            double *qr = e->qkv + (size_t)r * 3 * D_MODEL;
            for (int j = 0; j < 3 * D_MODEL; ++j) qr[j] += ly->qkv_b[j];
        }

        for (int b = 0; b < B; ++b) {
            const double *base = e->qkv + (size_t)b * T_TOKENS * 3 * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                double *sc = e->scores + ((size_t)b * HEADS + hd) * T_TOKENS * T_TOKENS;
                gemm_f64(1, T_TOKENS, T_TOKENS, HD, inv_sqrt_hd,
                         base + hd * HD, 3 * D_MODEL,
                         base + D_MODEL + hd * HD, 3 * D_MODEL,
                         0.0, sc, T_TOKENS);
            }
        }
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            double *sr = e->scores + (size_t)r * T_TOKENS;
            double mx = sr[0];
            for (int j = 1; j < T_TOKENS; ++j) if (sr[j] > mx) mx = sr[j];
            for (int j = 0; j < T_TOKENS; ++j) sr[j] -= mx;
        }
#if HAS_ACCELERATE
        vvexp(e->scores, e->scores, &total_scores);
#else
        for (int i = 0; i < total_scores; ++i) e->scores[i] = exp(e->scores[i]);
#endif
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            double *sr = e->scores + (size_t)r * T_TOKENS;
            double s = 0.0;
            for (int j = 0; j < T_TOKENS; ++j) s += sr[j];
            double inv = 1.0 / s;
            for (int j = 0; j < T_TOKENS; ++j) sr[j] *= inv;
        }
        for (int b = 0; b < B; ++b) {
            const double *base = e->qkv + (size_t)b * T_TOKENS * 3 * D_MODEL;
            double *obase = e->attn_out + (size_t)b * T_TOKENS * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                const double *sc = e->scores + ((size_t)b * HEADS + hd) * T_TOKENS * T_TOKENS;
                gemm_f64(0, T_TOKENS, HD, T_TOKENS, 1.0,
                         sc, T_TOKENS,
                         base + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                         0.0, obase + hd * HD, D_MODEL);
            }
        }
        for (int r = 0; r < N; ++r) {
            double *hr = e->h + (size_t)r * D_MODEL;
            for (int j = 0; j < D_MODEL; ++j) hr[j] += ly->out_b[j];
        }
        gemm_f64(0, N, D_MODEL, D_MODEL, 1.0, e->attn_out, D_MODEL, ly->out_wt, D_MODEL, 1.0, e->h, D_MODEL);

        ln_f64(e->h, ly->ln2_w, ly->ln2_b, e->hn, N);
        gemm_f64(0, N, FFN_W, D_MODEL, 1.0, e->hn, D_MODEL, ly->f1_wt, FFN_W, 0.0, e->ffn, FFN_W);
        for (int r = 0; r < N; ++r) {
            double *fr = e->ffn + (size_t)r * FFN_W;
            for (int j = 0; j < FFN_W; ++j) {
                double v = fr[j] + ly->f1_b[j];
                fr[j] = v > 0.0 ? v : 0.0;
            }
        }
        for (int r = 0; r < N; ++r) {
            double *hr = e->h + (size_t)r * D_MODEL;
            for (int j = 0; j < D_MODEL; ++j) hr[j] += ly->f2_b[j];
        }
        gemm_f64(0, N, D_MODEL, FFN_W, 1.0, e->ffn, FFN_W, ly->f2_wt, D_MODEL, 1.0, e->h, D_MODEL);
    }

    for (int b = 0; b < B; ++b) {
        const double *g_tok = e->h + ((size_t)b * T_TOKENS + (T_TOKENS - 1)) * D_MODEL;
        double normed[D_MODEL];
        ln_f64(g_tok, e->norm_w, e->norm_b, normed, 1);
        double acc = e->head_b;
        for (int j = 0; j < D_MODEL; ++j) acc += normed[j] * e->head_w[j];
        out[b] = acc;
    }
}

static PyObject *py_create_f32(PyObject *self, PyObject *args) {
    PyObject *tidx, *mean, *sd, *embed, *tile_wt, *tile_b, *player_wt, *player_b, *glob_wt, *glob_b;
    PyObject *layers_seq, *norm_w, *norm_b, *head_w, *head_b;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOO",
                          &tidx, &mean, &sd, &embed, &tile_wt, &tile_b,
                          &player_wt, &player_b, &glob_wt, &glob_b,
                          &layers_seq, &norm_w, &norm_b, &head_w, &head_b)) {
        return NULL;
    }
    if (!PySequence_Check(layers_seq) || PySequence_Size(layers_seq) != LAYERS) {
        PyErr_SetString(PyExc_ValueError, "layers must have length 4");
        return NULL;
    }
    EngineF32 *e = (EngineF32 *)calloc(1, sizeof(EngineF32));
    if (!e) return PyErr_NoMemory();

    if (copy_buf_bytes(tidx, e->tidx, sizeof(e->tidx), "tidx") < 0 ||
        copy_buf_bytes(mean, e->mean, sizeof(e->mean), "mean") < 0 ||
        copy_buf_bytes(sd, e->sd, sizeof(e->sd), "sd") < 0 ||
        copy_buf_bytes(embed, e->embed, sizeof(e->embed), "embed") < 0 ||
        copy_buf_bytes(tile_wt, e->tile_wt, sizeof(e->tile_wt), "tile_wt") < 0 ||
        copy_buf_bytes(tile_b, e->tile_b, sizeof(e->tile_b), "tile_b") < 0 ||
        copy_buf_bytes(player_wt, e->player_wt, sizeof(e->player_wt), "player_wt") < 0 ||
        copy_buf_bytes(player_b, e->player_b, sizeof(e->player_b), "player_b") < 0 ||
        copy_buf_bytes(glob_wt, e->glob_wt, sizeof(e->glob_wt), "glob_wt") < 0 ||
        copy_buf_bytes(glob_b, e->glob_b, sizeof(e->glob_b), "glob_b") < 0 ||
        copy_buf_bytes(norm_w, e->norm_w, sizeof(e->norm_w), "norm_w") < 0 ||
        copy_buf_bytes(norm_b, e->norm_b, sizeof(e->norm_b), "norm_b") < 0 ||
        copy_buf_bytes(head_w, e->head_w, sizeof(e->head_w), "head_w") < 0 ||
        copy_buf_bytes(head_b, &e->head_b, sizeof(e->head_b), "head_b") < 0) {
        free(e);
        return NULL;
    }
    for (int k = 0; k < N_TILES * TOKEN_W; ++k) {
        if (e->tidx[k] < 0 || e->tidx[k] >= WIDTH) {
            free(e);
            PyErr_SetString(PyExc_ValueError, "tidx index out of range");
            return NULL;
        }
    }
    for (int l = 0; l < LAYERS; ++l) {
        PyObject *tup = PySequence_GetItem(layers_seq, l);
        if (!tup) { free(e); return NULL; }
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
        if (!ok) { free(e); return NULL; }
    }
    PyObject *cap = PyCapsule_New(e, CAPSULE_F32, destroy_f32);
    if (!cap) free(e);
    return cap;
}

static PyObject *py_create_f64(PyObject *self, PyObject *args) {
    PyObject *tidx, *mean, *sd, *embed, *tile_wt, *tile_b, *player_wt, *player_b, *glob_wt, *glob_b;
    PyObject *layers_seq, *norm_w, *norm_b, *head_w, *head_b;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOO",
                          &tidx, &mean, &sd, &embed, &tile_wt, &tile_b,
                          &player_wt, &player_b, &glob_wt, &glob_b,
                          &layers_seq, &norm_w, &norm_b, &head_w, &head_b)) {
        return NULL;
    }
    if (!PySequence_Check(layers_seq) || PySequence_Size(layers_seq) != LAYERS) {
        PyErr_SetString(PyExc_ValueError, "layers must have length 4");
        return NULL;
    }
    EngineF64 *e = (EngineF64 *)calloc(1, sizeof(EngineF64));
    if (!e) return PyErr_NoMemory();

    if (copy_buf_bytes(tidx, e->tidx, sizeof(e->tidx), "tidx") < 0 ||
        copy_buf_bytes(mean, e->mean, sizeof(e->mean), "mean") < 0 ||
        copy_buf_bytes(sd, e->sd, sizeof(e->sd), "sd") < 0 ||
        copy_buf_bytes(embed, e->embed, sizeof(e->embed), "embed") < 0 ||
        copy_buf_bytes(tile_wt, e->tile_wt, sizeof(e->tile_wt), "tile_wt") < 0 ||
        copy_buf_bytes(tile_b, e->tile_b, sizeof(e->tile_b), "tile_b") < 0 ||
        copy_buf_bytes(player_wt, e->player_wt, sizeof(e->player_wt), "player_wt") < 0 ||
        copy_buf_bytes(player_b, e->player_b, sizeof(e->player_b), "player_b") < 0 ||
        copy_buf_bytes(glob_wt, e->glob_wt, sizeof(e->glob_wt), "glob_wt") < 0 ||
        copy_buf_bytes(glob_b, e->glob_b, sizeof(e->glob_b), "glob_b") < 0 ||
        copy_buf_bytes(norm_w, e->norm_w, sizeof(e->norm_w), "norm_w") < 0 ||
        copy_buf_bytes(norm_b, e->norm_b, sizeof(e->norm_b), "norm_b") < 0 ||
        copy_buf_bytes(head_w, e->head_w, sizeof(e->head_w), "head_w") < 0 ||
        copy_buf_bytes(head_b, &e->head_b, sizeof(e->head_b), "head_b") < 0) {
        free(e);
        return NULL;
    }
    for (int k = 0; k < N_TILES * TOKEN_W; ++k) {
        if (e->tidx[k] < 0 || e->tidx[k] >= WIDTH) {
            free(e);
            PyErr_SetString(PyExc_ValueError, "tidx index out of range");
            return NULL;
        }
    }
    for (int l = 0; l < LAYERS; ++l) {
        PyObject *tup = PySequence_GetItem(layers_seq, l);
        if (!tup) { free(e); return NULL; }
        PyObject *o[12];
        int ok = PyArg_ParseTuple(tup, "OOOOOOOOOOOO",
                                  &o[0], &o[1], &o[2], &o[3], &o[4], &o[5],
                                  &o[6], &o[7], &o[8], &o[9], &o[10], &o[11]);
        if (ok) {
            LayerF64 *ly = &e->layers[l];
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
        if (!ok) { free(e); return NULL; }
    }
    PyObject *cap = PyCapsule_New(e, CAPSULE_F64, destroy_f64);
    if (!cap) free(e);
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
    Py_ssize_t row_bytes = (Py_ssize_t)WIDTH * (Py_ssize_t)sizeof(float);
    if (xv.len % row_bytes != 0) {
        PyBuffer_Release(&xv); PyBuffer_Release(&ov);
        PyErr_SetString(PyExc_ValueError, "x must have shape (B, 1324) float32");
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
            for (int b = 0; b < B; ++b) {
                const float *xr = xin + (size_t)b * WIDTH;
                float *yr = e->x_std + (size_t)b * WIDTH;
                for (int j = 0; j < WIDTH; ++j) yr[j] = (xr[j] - e->mean[j]) / e->sd[j];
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

static PyObject *py_forward_query_f32(PyObject *self, PyObject *args) {
#if HAS_ACCELERATE && HAS_NEON
    return forward_f32_impl(args, 2);
#else
    PyErr_SetString(PyExc_RuntimeError, "global query probe requires Apple Silicon Accelerate");
    return NULL;
#endif
}

static PyObject *py_forward_interleaved_f32(PyObject *self, PyObject *args) {
#if HAS_ACCELERATE && HAS_NEON
    return forward_f32_impl(args, 3);
#else
    PyErr_SetString(PyExc_RuntimeError, "global query probe requires Apple Silicon Accelerate");
    return NULL;
#endif
}

static PyObject *py_forward_packed_f32(PyObject *self, PyObject *args) {
#if HAS_ACCELERATE && HAS_NEON
    return forward_f32_impl(args, 4);
#else
    PyErr_SetString(PyExc_RuntimeError, "global query probe requires Apple Silicon Accelerate");
    return NULL;
#endif
}

static PyObject *py_forward_qk8_f32(PyObject *self, PyObject *args) {
#if HAS_ACCELERATE && HAS_NEON
    return forward_f32_impl(args, 5);
#else
    PyErr_SetString(PyExc_RuntimeError, "global query probe requires Apple Silicon Accelerate");
    return NULL;
#endif
}

static PyObject *py_forward_f64(PyObject *self, PyObject *args) {
    PyObject *cap, *x_obj, *out_obj;
    int standardize = 1;
    if (!PyArg_ParseTuple(args, "OOO|p", &cap, &x_obj, &out_obj, &standardize)) return NULL;
    EngineF64 *e = (EngineF64 *)PyCapsule_GetPointer(cap, CAPSULE_F64);
    if (!e) return NULL;
    Py_buffer xv, ov;
    if (PyObject_GetBuffer(x_obj, &xv, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (PyObject_GetBuffer(out_obj, &ov, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&xv);
        return NULL;
    }
    Py_ssize_t row_bytes = (Py_ssize_t)WIDTH * (Py_ssize_t)sizeof(double);
    if (xv.len % row_bytes != 0) {
        PyBuffer_Release(&xv); PyBuffer_Release(&ov);
        PyErr_SetString(PyExc_ValueError, "x must have shape (B, 1324) float64");
        return NULL;
    }
    Py_ssize_t rows = xv.len / row_bytes;
    if (rows > INT_MAX / (T_TOKENS * FFN_W)) {
        PyBuffer_Release(&xv); PyBuffer_Release(&ov);
        PyErr_SetString(PyExc_ValueError, "tiles batch exceeds the native indexing limit");
        return NULL;
    }
    int B = (int)rows;
    if (ov.len != (Py_ssize_t)B * (Py_ssize_t)sizeof(double)) {
        PyBuffer_Release(&xv); PyBuffer_Release(&ov);
        PyErr_SetString(PyExc_ValueError, "out must have shape (B,) float64");
        return NULL;
    }
    if (B > 0) {
        if (ensure_ws_f64(e, B) < 0) {
            PyBuffer_Release(&xv); PyBuffer_Release(&ov);
            return NULL;
        }
        const double *xin = (const double *)xv.buf;
        if (standardize) {
            for (int b = 0; b < B; ++b) {
                const double *xr = xin + (size_t)b * WIDTH;
                double *yr = e->x_std + (size_t)b * WIDTH;
                for (int j = 0; j < WIDTH; ++j) yr[j] = (xr[j] - e->mean[j]) / e->sd[j];
            }
            run_standardized_f64(e, e->x_std, B, (double *)ov.buf);
        } else {
            run_standardized_f64(e, xin, B, (double *)ov.buf);
        }
    }
    PyBuffer_Release(&xv);
    PyBuffer_Release(&ov);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"create_f32", py_create_f32, METH_VARARGS, "Create reusable float32 tiles transformer engine."},
    {"create_f64", py_create_f64, METH_VARARGS, "Create reusable float64 tiles transformer engine."},
    {"forward_f32", py_forward_f32, METH_VARARGS, "Run fused float32 forward pass on (B, 1324) rows."},
    {"forward_interleaved_f32", py_forward_interleaved_f32, METH_VARARGS, "Offline four-row LayerNorm probe."},
    {"forward_qk8_f32", py_forward_qk8_f32, METH_VARARGS, "Offline packed Apple Silicon QK8 probe."},
    {"forward_packed_f32", py_forward_packed_f32, METH_VARARGS, "Offline first-layer tile reuse probe."},
    {"forward_query_f32", py_forward_query_f32, METH_VARARGS, "Offline float32 probe with one final query."},
    {"forward_global_f32", py_forward_global_f32, METH_VARARGS, "Offline float32 probe with compact final projection."},
    {"forward_f64", py_forward_f64, METH_VARARGS, "Run fused float64 forward pass on (B, 1324) rows."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "_tiles_accel",
    "Native C + Apple Accelerate forward pass for TilesValueNet.",
    -1,
    methods
};

PyMODINIT_FUNC PyInit__tiles_accel(void) {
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
