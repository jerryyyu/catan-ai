// C++17 / Apple Accelerate engine for encoder-v3 observation extension and
// TilesValueNetV3 inference (both float32 and float64).
//
// Features:
//  1. 64-bit bitmask BFS extend_v3 (f64->f64, f64->f32, f32->f32) with exact
//     board-hit memcpy of the 396 graph columns and exact scalar belief math.
//  2. Fused TilesV3Engine<float> and TilesV3Engine<double> with:
//     - 8-entry LRU static-tile online-softmax Layer-0 board cache (exact
//       memcmp key verification, zero false hits), eliminating tile gather,
//       standardize, tile_proj, Layer-0 tile LN1/QKV, and 19x19 tile-tile
//       QK^T/softmax/AV on constant-board batches;
//     - per-tile input deduplication before projection & Layer-0 QKV on
//       mixed-board batches;
//     - Layer-3 last-token-only Q, attention, out_proj, LN2, FFN1, FFN2;
//     - 4-accumulator NEON LayerNorm (on ARM64) and L2-friendly B<=32 chunking;
//     - Apple Accelerate BLAS + vForce on macOS with portable C++17 fallback.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define V3_HAS_ACCELERATE 1
#else
#define V3_HAS_ACCELERATE 0
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#define V3_HAS_NEON 1
#else
#define V3_HAS_NEON 0
#endif

namespace {

constexpr int V2_WIDTH = 1324;
constexpr int V3_WIDTH = 1797;
constexpr int V0 = 152;
constexpr int E0 = 908;
constexpr int P0 = 1196;
constexpr int G0 = 1304;
constexpr int XV0 = 1324;
constexpr int XE0 = 1648;
constexpr int XP0 = 1720;
constexpr int XG0 = 1756;

constexpr int N_TILES = 19;
constexpr int N_VERTS = 54;
constexpr int N_EDGES = 72;
constexpr int N_PLAYERS = 4;
constexpr int N_DYN = 5;       // 4 players + 1 global
constexpr int T_TOKENS = 24;
constexpr int D_MODEL = 128;
constexpr int HEADS = 4;
constexpr int HD = 32;
constexpr int FFN_W = 256;
constexpr int LAYERS = 4;
constexpr int CHUNK_B = 32;    // stays inside L2 cache on Apple Silicon
constexpr int BOARD_CACHE_SLOTS = 8;

constexpr double DECK[5] = {5.0, 14.0, 2.0, 2.0, 2.0};
constexpr float LN_EPS_F32 = 1e-5f;
constexpr double LN_EPS_F64 = 1e-5;

// ---------------------------------------------------------------------------
// Portable + Accelerate BLAS / exp primitives
// ---------------------------------------------------------------------------

inline void gemm_t(int trans_b, int M, int N, int K, float alpha,
                   const float* A, int lda, const float* B, int ldb,
                   float beta, float* C, int ldc) {
#if V3_HAS_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int i = 0; i < M; ++i) {
        float* ci = C + static_cast<size_t>(i) * ldc;
        const float* ai = A + static_cast<size_t>(i) * lda;
        if (beta == 0.0f) {
            for (int j = 0; j < N; ++j) ci[j] = 0.0f;
        } else if (beta != 1.0f) {
            for (int j = 0; j < N; ++j) ci[j] *= beta;
        }
        if (!trans_b) {
            for (int k = 0; k < K; ++k) {
                float a = alpha * ai[k];
                const float* bk = B + static_cast<size_t>(k) * ldb;
                for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
            }
        } else {
            for (int j = 0; j < N; ++j) {
                const float* bj = B + static_cast<size_t>(j) * ldb;
                float s = 0.0f;
                for (int k = 0; k < K; ++k) s += ai[k] * bj[k];
                ci[j] += alpha * s;
            }
        }
    }
#endif
}

inline void gemm_t(int trans_b, int M, int N, int K, double alpha,
                   const double* A, int lda, const double* B, int ldb,
                   double beta, double* C, int ldc) {
#if V3_HAS_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int i = 0; i < M; ++i) {
        double* ci = C + static_cast<size_t>(i) * ldc;
        const double* ai = A + static_cast<size_t>(i) * lda;
        if (beta == 0.0) {
            for (int j = 0; j < N; ++j) ci[j] = 0.0;
        } else if (beta != 1.0) {
            for (int j = 0; j < N; ++j) ci[j] *= beta;
        }
        if (!trans_b) {
            for (int k = 0; k < K; ++k) {
                double a = alpha * ai[k];
                const double* bk = B + static_cast<size_t>(k) * ldb;
                for (int j = 0; j < N; ++j) ci[j] += a * bk[j];
            }
        } else {
            for (int j = 0; j < N; ++j) {
                const double* bj = B + static_cast<size_t>(j) * ldb;
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += ai[k] * bj[k];
                ci[j] += alpha * s;
            }
        }
    }
#endif
}

inline void vexp_t(float* x, int n) {
#if V3_HAS_ACCELERATE
    vvexpf(x, x, &n);
#else
    for (int i = 0; i < n; ++i) x[i] = std::exp(x[i]);
#endif
}

inline void vexp_t(double* x, int n) {
#if V3_HAS_ACCELERATE
    vvexp(x, x, &n);
#else
    for (int i = 0; i < n; ++i) x[i] = std::exp(x[i]);
#endif
}

inline void ln_t(const float* __restrict x, const float* __restrict w,
                 const float* __restrict b, float* __restrict y, int rows) {
    constexpr float invD = 1.0f / static_cast<float>(D_MODEL);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * D_MODEL;
        float* yr = y + static_cast<size_t>(r) * D_MODEL;
#if V3_HAS_NEON
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < D_MODEL; j += 16) {
            s0 = vaddq_f32(s0, vld1q_f32(xr + j));
            s1 = vaddq_f32(s1, vld1q_f32(xr + j + 4));
            s2 = vaddq_f32(s2, vld1q_f32(xr + j + 8));
            s3 = vaddq_f32(s3, vld1q_f32(xr + j + 12));
        }
        float mu = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * invD;
        float32x4_t muv = vdupq_n_f32(mu);
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < D_MODEL; j += 16) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + j), muv);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xr + j + 4), muv);
            float32x4_t d2 = vsubq_f32(vld1q_f32(xr + j + 8), muv);
            float32x4_t d3 = vsubq_f32(vld1q_f32(xr + j + 12), muv);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
            v2 = vfmaq_f32(v2, d2, d2);
            v3 = vfmaq_f32(v3, d3, d3);
        }
        float var = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3))) * invD;
        float32x4_t invv = vdupq_n_f32(1.0f / std::sqrt(var + LN_EPS_F32));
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
        for (int j = 0; j < D_MODEL; ++j) {
            float d = xr[j] - mu;
            var += d * d;
        }
        float inv = 1.0f / std::sqrt(var * invD + LN_EPS_F32);
        for (int j = 0; j < D_MODEL; ++j) yr[j] = (xr[j] - mu) * inv * w[j] + b[j];
#endif
    }
}

inline void ln_t(const double* __restrict x, const double* __restrict w,
                 const double* __restrict b, double* __restrict y, int rows) {
    constexpr double invD = 1.0 / static_cast<double>(D_MODEL);
    for (int r = 0; r < rows; ++r) {
        const double* xr = x + static_cast<size_t>(r) * D_MODEL;
        double* yr = y + static_cast<size_t>(r) * D_MODEL;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int j = 0; j < D_MODEL; j += 4) {
            s0 += xr[j];
            s1 += xr[j + 1];
            s2 += xr[j + 2];
            s3 += xr[j + 3];
        }
        double mu = (s0 + s1 + s2 + s3) * invD;
        double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
        for (int j = 0; j < D_MODEL; j += 4) {
            double d0 = xr[j] - mu, d1 = xr[j + 1] - mu;
            double d2 = xr[j + 2] - mu, d3 = xr[j + 3] - mu;
            v0 += d0 * d0;
            v1 += d1 * d1;
            v2 += d2 * d2;
            v3 += d3 * d3;
        }
        double inv = 1.0 / std::sqrt((v0 + v1 + v2 + v3) * invD + LN_EPS_F64);
        for (int j = 0; j < D_MODEL; ++j) yr[j] = (xr[j] - mu) * inv * w[j] + b[j];
    }
}

inline void add_bias_t(float* __restrict x, const float* __restrict b, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float* xr = x + static_cast<size_t>(r) * cols;
#if V3_HAS_NEON
        int j = 0;
        for (; j + 4 <= cols; j += 4) {
            vst1q_f32(xr + j, vaddq_f32(vld1q_f32(xr + j), vld1q_f32(b + j)));
        }
        for (; j < cols; ++j) xr[j] += b[j];
#else
        for (int j = 0; j < cols; ++j) xr[j] += b[j];
#endif
    }
}

inline void add_bias_t(double* __restrict x, const double* __restrict b, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        double* xr = x + static_cast<size_t>(r) * cols;
        for (int j = 0; j < cols; ++j) xr[j] += b[j];
    }
}

inline void bias_relu_t(float* __restrict x, const float* __restrict b, int rows, int cols) {
#if V3_HAS_NEON
    float32x4_t zero = vdupq_n_f32(0.0f);
#endif
    for (int r = 0; r < rows; ++r) {
        float* xr = x + static_cast<size_t>(r) * cols;
#if V3_HAS_NEON
        for (int j = 0; j < cols; j += 4) {
            vst1q_f32(xr + j, vmaxq_f32(vaddq_f32(vld1q_f32(xr + j), vld1q_f32(b + j)), zero));
        }
#else
        for (int j = 0; j < cols; ++j) {
            float v = xr[j] + b[j];
            xr[j] = v > 0.0f ? v : 0.0f;
        }
#endif
    }
}

inline void bias_relu_t(double* __restrict x, const double* __restrict b, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        double* xr = x + static_cast<size_t>(r) * cols;
        for (int j = 0; j < cols; ++j) {
            double v = xr[j] + b[j];
            xr[j] = v > 0.0 ? v : 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast 64-bit bitmask encoder-v3 extension (exact match to encoding_v3.extend)
// ---------------------------------------------------------------------------

template <typename InT, typename OutT>
void extend_v3_impl(
    const InT* x2, int n,
    const int32_t* nbr,       // [54 * 3], padded with 54
    const int32_t* nbe,       // [54 * 3], padded with 72
    const int32_t* e_u,       // [72]
    const int32_t* e_v,       // [72]
    const uint64_t* v_adj,    // [54] neighbor bitmask per vertex
    const double* ctx_played, // [4 * 3]
    int phase_idx,            // 0..8 or -1
    int is_setup,
    int is_setup_road,
    int is_setup_settlement,
    int pending_vertex,       // -1 if None
    int rolled,
    int played_dev,
    int free_roads,
    int has_root,
    const double* root_own,   // [5]
    double root_knights,
    const double* ctx_bought, // [5]
    int has_offer,
    int offer_prop,
    int offer_rec,
    const double* offer_give, // [5]
    const double* offer_want, // [5]
    OutT* out                 // [n * 1797]
) {
    bool have_prev = false;
    uint64_t prev_b[4] = {0, 0, 0, 0};
    uint64_t prev_rlo[4] = {0, 0, 0, 0};
    uint64_t prev_rhi[4] = {0, 0, 0, 0};

    constexpr uint64_t ALL_V = (1ULL << N_VERTS) - 1ULL;

    for (int b = 0; b < n; ++b) {
        const InT* xb = x2 + static_cast<size_t>(b) * V2_WIDTH;
        OutT* ob = out + static_cast<size_t>(b) * V3_WIDTH;

        if constexpr (sizeof(InT) == sizeof(OutT)) {
            std::memcpy(ob, xb, static_cast<size_t>(V2_WIDTH) * sizeof(OutT));
        } else {
            for (int j = 0; j < V2_WIDTH; ++j) ob[j] = static_cast<OutT>(xb[j]);
        }

        // Extract 54-bit building masks and 72-bit road masks per relative seat.
        uint64_t bmask[4] = {0, 0, 0, 0};
        const InT* vb = xb + V0;
        for (int v = 0; v < N_VERTS; ++v) {
            const InT* vv = vb + v * 14;
            uint64_t bit = 1ULL << v;
            if (static_cast<double>(vv[0]) + static_cast<double>(vv[1]) > 0.0) bmask[0] |= bit;
            if (static_cast<double>(vv[2]) + static_cast<double>(vv[3]) > 0.0) bmask[1] |= bit;
            if (static_cast<double>(vv[4]) + static_cast<double>(vv[5]) > 0.0) bmask[2] |= bit;
            if (static_cast<double>(vv[6]) + static_cast<double>(vv[7]) > 0.0) bmask[3] |= bit;
        }
        uint64_t rlo[4] = {0, 0, 0, 0};
        uint64_t rhi[4] = {0, 0, 0, 0};
        const InT* rb = xb + E0;
        for (int e = 0; e < 64; ++e) {
            const InT* re = rb + e * 4;
            uint64_t bit = 1ULL << e;
            if (static_cast<double>(re[0]) > 0.0) rlo[0] |= bit;
            if (static_cast<double>(re[1]) > 0.0) rlo[1] |= bit;
            if (static_cast<double>(re[2]) > 0.0) rlo[2] |= bit;
            if (static_cast<double>(re[3]) > 0.0) rlo[3] |= bit;
        }
        for (int e = 64; e < N_EDGES; ++e) {
            const InT* re = rb + e * 4;
            uint64_t bit = 1ULL << (e - 64);
            if (static_cast<double>(re[0]) > 0.0) rhi[0] |= bit;
            if (static_cast<double>(re[1]) > 0.0) rhi[1] |= bit;
            if (static_cast<double>(re[2]) > 0.0) rhi[2] |= bit;
            if (static_cast<double>(re[3]) > 0.0) rhi[3] |= bit;
        }

        // Exact board-hit check: if all 12 bitmasks match the previous row,
        // copy all 396 graph columns (XV0..XP0) directly.
        if (have_prev &&
            bmask[0] == prev_b[0] && bmask[1] == prev_b[1] &&
            bmask[2] == prev_b[2] && bmask[3] == prev_b[3] &&
            rlo[0] == prev_rlo[0] && rhi[0] == prev_rhi[0] &&
            rlo[1] == prev_rlo[1] && rhi[1] == prev_rhi[1] &&
            rlo[2] == prev_rlo[2] && rhi[2] == prev_rhi[2] &&
            rlo[3] == prev_rlo[3] && rhi[3] == prev_rhi[3]) {
            std::memcpy(ob + XV0, out + static_cast<size_t>(b - 1) * V3_WIDTH + XV0,
                        static_cast<size_t>(XP0 - XV0) * sizeof(OutT));
        } else {
            have_prev = true;
            for (int k = 0; k < 4; ++k) {
                prev_b[k] = bmask[k];
                prev_rlo[k] = rlo[k];
                prev_rhi[k] = rhi[k];
            }

            uint64_t occ = bmask[0] | bmask[1] | bmask[2] | bmask[3];
            uint64_t any_rlo = rlo[0] | rlo[1] | rlo[2] | rlo[3];
            uint64_t any_rhi = rhi[0] | rhi[1] | rhi[2] | rhi[3];

            uint64_t touch[4] = {0, 0, 0, 0};
            for (int k = 0; k < 4; ++k) {
                uint64_t m = rlo[k];
                while (m) {
                    int e = __builtin_ctzll(m);
                    m &= m - 1;
                    touch[k] |= (1ULL << e_u[e]) | (1ULL << e_v[e]);
                }
                m = rhi[k];
                while (m) {
                    int e = 64 + __builtin_ctzll(m);
                    m &= m - 1;
                    touch[k] |= (1ULL << e_u[e]) | (1ULL << e_v[e]);
                }
            }

            uint64_t blocked = occ;
            {
                uint64_t m = occ;
                while (m) {
                    int v = __builtin_ctzll(m);
                    m &= m - 1;
                    blocked |= v_adj[v];
                }
            }
            uint64_t open_m = ALL_V & ~blocked;
            uint64_t buildable_m = is_setup ? open_m : (open_m & touch[0]);

            // 5-hop road distance BFS per relative seat k=0..3.
            uint8_t dist[4][N_VERTS];
            for (int k = 0; k < 4; ++k) {
                uint64_t other_occ = occ & ~bmask[k];
                uint64_t ok_rlo = ~(any_rlo & ~rlo[k]);
                uint64_t ok_rhi = ~(any_rhi & ~rhi[k]);
                uint64_t reached = bmask[k] | touch[k];
                uint64_t frontier = reached & ~other_occ;
                std::memset(dist[k], 5, N_VERTS);
                {
                    uint64_t m = reached;
                    while (m) {
                        int v = __builtin_ctzll(m);
                        m &= m - 1;
                        dist[k][v] = 0;
                    }
                }
                for (int step = 1; step <= 4 && frontier; ++step) {
                    uint64_t next_f = 0;
                    uint64_t m = frontier;
                    while (m) {
                        int v = __builtin_ctzll(m);
                        m &= m - 1;
                        const int32_t* nv = nbr + v * 3;
                        const int32_t* ev = nbe + v * 3;
                        for (int j = 0; j < 3; ++j) {
                            int w = nv[j];
                            if (w >= N_VERTS) break;
                            int e = ev[j];
                            int ok = (e < 64) ? static_cast<int>((ok_rlo >> e) & 1ULL)
                                              : static_cast<int>((ok_rhi >> (e - 64)) & 1ULL);
                            if (ok) next_f |= (1ULL << w);
                        }
                    }
                    uint64_t newly = next_f & ~reached;
                    reached |= newly;
                    {
                        uint64_t mm = newly;
                        while (mm) {
                            int v = __builtin_ctzll(mm);
                            mm &= mm - 1;
                            dist[k][v] = static_cast<uint8_t>(step);
                        }
                    }
                    frontier = newly & ~other_occ;
                }
            }

            OutT* vx = ob + XV0;
            for (int v = 0; v < N_VERTS; ++v) {
                OutT* dst = vx + v * 6;
                dst[0] = static_cast<OutT>((open_m >> v) & 1ULL);
                dst[1] = static_cast<OutT>((buildable_m >> v) & 1ULL);
                dst[2] = static_cast<OutT>(static_cast<double>(dist[0][v]) / 5.0);
                dst[3] = static_cast<OutT>(static_cast<double>(dist[1][v]) / 5.0);
                dst[4] = static_cast<OutT>(static_cast<double>(dist[2][v]) / 5.0);
                dst[5] = static_cast<OutT>(static_cast<double>(dist[3][v]) / 5.0);
            }

            OutT* ex = ob + XE0;
            if (is_setup_settlement) {
                std::memset(ex, 0, static_cast<size_t>(N_EDGES) * sizeof(OutT));
            } else if (is_setup_road) {
                for (int e = 0; e < N_EDGES; ++e) {
                    int empty = (e < 64) ? !((any_rlo >> e) & 1ULL) : !((any_rhi >> (e - 64)) & 1ULL);
                    ex[e] = (empty && (e_u[e] == pending_vertex || e_v[e] == pending_vertex))
                                ? static_cast<OutT>(1.0)
                                : static_cast<OutT>(0.0);
                }
            } else {
                uint64_t mine_ok = bmask[0] | (touch[0] & ~(occ & ~bmask[0]));
                for (int e = 0; e < N_EDGES; ++e) {
                    int empty = (e < 64) ? !((any_rlo >> e) & 1ULL) : !((any_rhi >> (e - 64)) & 1ULL);
                    int ok = empty && (((mine_ok >> e_u[e]) | (mine_ok >> e_v[e])) & 1ULL);
                    ex[e] = ok ? static_cast<OutT>(1.0) : static_cast<OutT>(0.0);
                }
            }
        }

        // Player & global columns (double-precision scalar math matching NumPy rint / belief).
        double dev_c[4], knights[4], own[5];
        double sum_dev = 0.0, sum_kn = 0.0;
        for (int k = 0; k < 4; ++k) {
            dev_c[k] = std::rint(static_cast<double>(xb[P0 + k * 27 + 8]) * 25.0);
            knights[k] = std::rint(static_cast<double>(xb[P0 + k * 27 + 7]) * 14.0);
            sum_dev += dev_c[k];
            sum_kn += knights[k];
        }
        for (int c = 0; c < 5; ++c) own[c] = std::rint(static_cast<double>(xb[G0 + c]));

        double bought_l[5] = {0, 0, 0, 0, 0};
        double played_l[3] = {0, 0, 0};
        double kn_l = 0.0;
        if (has_root) {
            for (int c = 0; c < 5; ++c) {
                double d = own[c] - root_own[c];
                bought_l[c] = d > 0.0 ? d : 0.0;
            }
            for (int c = 0; c < 3; ++c) {
                double d = root_own[c + 2] - own[c + 2];
                played_l[c] = d > 0.0 ? d : 0.0;
            }
            double dk = knights[0] - root_knights;
            kn_l = dk > 0.0 ? dk : 0.0;
        }

        double played[4][3];
        double sum_pl[3] = {0.0, 0.0, 0.0};
        double sum_pl_all = 0.0;
        for (int k = 0; k < 4; ++k) {
            for (int c = 0; c < 3; ++c) {
                double v = ctx_played[k * 3 + c] + (k == 0 ? played_l[c] : 0.0);
                played[k][c] = v;
                sum_pl[c] += v;
                sum_pl_all += v;
            }
        }

        double pool[5];
        pool[0] = DECK[0] - own[0];
        pool[1] = DECK[1] - own[1] - sum_kn;
        for (int c = 0; c < 3; ++c) pool[c + 2] = DECK[c + 2] - own[c + 2] - sum_pl[c];
        double u = 0.0;
        for (int c = 0; c < 5; ++c) {
            if (pool[c] < 0.0) pool[c] = 0.0;
            u += pool[c];
        }
        double share[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (u > 0.0) {
            for (int c = 0; c < 5; ++c) share[c] = pool[c] / u;
        }

        OutT* px = ob + XP0;
        for (int k = 0; k < 4; ++k) {
            OutT* pk = px + k * 9;
            pk[0] = static_cast<OutT>(played[k][0] / 2.0);
            pk[1] = static_cast<OutT>(played[k][1] / 2.0);
            pk[2] = static_cast<OutT>(played[k][2] / 2.0);
            if (k == 0) {
                for (int c = 0; c < 5; ++c) pk[3 + c] = static_cast<OutT>(own[c] / DECK[c]);
                pk[8] = own[0] > 0.0 ? static_cast<OutT>(1.0) : static_cast<OutT>(0.0);
            } else {
                for (int c = 0; c < 5; ++c) pk[3 + c] = static_cast<OutT>((dev_c[k] * share[c]) / DECK[c]);
                if (pool[0] > 0.0 && dev_c[k] > 0.0) {
                    int h = static_cast<int>(dev_c[k]);
                    double none = 1.0;
                    double kp = pool[0];
                    for (int i = 0; i < h; ++i) {
                        double denom = u - static_cast<double>(i);
                        double num = u - kp - static_cast<double>(i);
                        if (num < 0.0) num = 0.0;
                        double step = (denom > 0.0) ? (num / denom) : 0.0;
                        none *= step;
                    }
                    pk[8] = static_cast<OutT>(1.0 - none);
                } else {
                    pk[8] = static_cast<OutT>(0.0);
                }
            }
        }

        OutT* gx = ob + XG0;
        std::memset(gx, 0, 41 * sizeof(OutT));
        for (int c = 0; c < 5; ++c) gx[c] = static_cast<OutT>(pool[c] / DECK[c]);
        double dk_rem = 25.0 - sum_dev - sum_kn - sum_pl_all;
        gx[5] = static_cast<OutT>((dk_rem > 0.0 ? dk_rem : 0.0) / 25.0);
        gx[6] = rolled ? static_cast<OutT>(1.0) : static_cast<OutT>(0.0);
        gx[7] = (played_dev || (played_l[0] + played_l[1] + played_l[2] > 0.0) || (kn_l > 0.0))
                    ? static_cast<OutT>(1.0)
                    : static_cast<OutT>(0.0);
        double bought[5];
        double b_tot = 0.0;
        for (int c = 0; c < 5; ++c) {
            bought[c] = ctx_bought[c] + bought_l[c];
            b_tot += bought[c];
        }
        gx[8] = static_cast<OutT>(b_tot);
        for (int c = 0; c < 4; ++c) {
            double p = own[c + 1] - bought[c + 1];
            gx[9 + c] = static_cast<OutT>(p > 0.0 ? p : 0.0);
        }
        if (phase_idx >= 0 && phase_idx < 9) gx[13 + phase_idx] = static_cast<OutT>(1.0);
        gx[22] = static_cast<OutT>(static_cast<double>(free_roads) / 2.0);
        if (has_offer) {
            if (offer_prop >= 0 && offer_prop < 4) gx[23 + offer_prop] = static_cast<OutT>(1.0);
            if (offer_rec >= 0 && offer_rec < 4) gx[27 + offer_rec] = static_cast<OutT>(1.0);
            for (int c = 0; c < 5; ++c) {
                gx[31 + c] = static_cast<OutT>(offer_give[c] / 19.0);
                gx[36 + c] = static_cast<OutT>(offer_want[c] / 19.0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TilesV3Engine<T> (FP32 and FP64)
// ---------------------------------------------------------------------------

struct Span {
    int start;
    int len;
};

template <typename T>
struct LayerT {
    T ln1_w[D_MODEL], ln1_b[D_MODEL];
    T qkv_wt[D_MODEL * 3 * D_MODEL], qkv_b[3 * D_MODEL];
    T out_wt[D_MODEL * D_MODEL], out_b[D_MODEL];
    T ln2_w[D_MODEL], ln2_b[D_MODEL];
    T f1_wt[D_MODEL * FFN_W], f1_b[FFN_W];
    T f2_wt[FFN_W * D_MODEL], f2_b[D_MODEL];
};

template <typename T>
struct BoardCacheEntry {
    bool valid = false;
    uint64_t hash = 0;
    uint64_t lru_tick = 0;
    int standardize = 1;
    std::vector<T> key_vals;               // exact packed tile-span inputs for memcmp
    T h0_tiles[N_TILES * D_MODEL];
    T qkv0_tiles[N_TILES * 3 * D_MODEL];
    T m_tt[HEADS * N_TILES];
    T Z_tt[HEADS * N_TILES];
    T C_tt[HEADS * N_TILES * HD];
};

template <typename T>
struct TilesV3Engine {
    int width = 0, tile_w = 0, player_w = 0, global_w = 0;
    std::vector<int32_t> tidx, pidx, gidx;
    std::vector<Span> tile_spans;
    int tile_span_total = 0;

    std::vector<T> mean, sd;
    T embed[T_TOKENS * D_MODEL];
    std::vector<T> tile_wt, player_wt, glob_wt;
    T tile_b[D_MODEL], player_b[D_MODEL], glob_b[D_MODEL];
    LayerT<T> layers[LAYERS];
    T norm_w[D_MODEL], norm_b[D_MODEL], head_w[D_MODEL], head_b = 0;

    // 8-entry LRU static-tile online-softmax cache
    BoardCacheEntry<T> board_cache[BOARD_CACHE_SLOTS];
    uint64_t cache_tick = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;

    // Reusable workspace sized for CHUNK_B
    std::vector<T> x_std, tile_in, player_in, glob_in;
    std::vector<T> tile_proj, player_proj, glob_proj;
    std::vector<T> h, hn, qkv, qkv_compact, scores, attn_out, ffn;
    std::vector<T> exp_buf1, exp_buf2, dyn_probs;
    std::vector<T> tile_key_tmp;

    void init_spans_and_ws() {
        // Compute minimal sorted contiguous column spans touched by tidx.
        std::vector<uint8_t> used(static_cast<size_t>(width), 0);
        for (int32_t idx : tidx) used[static_cast<size_t>(idx)] = 1;
        tile_spans.clear();
        tile_span_total = 0;
        int i = 0;
        while (i < width) {
            if (!used[static_cast<size_t>(i)]) { ++i; continue; }
            int s = i;
            while (i < width && used[static_cast<size_t>(i)]) ++i;
            tile_spans.push_back({s, i - s});
            tile_span_total += (i - s);
        }
        tile_key_tmp.resize(static_cast<size_t>(tile_span_total));
        for (int c = 0; c < BOARD_CACHE_SLOTS; ++c) {
            board_cache[c].key_vals.resize(static_cast<size_t>(tile_span_total));
        }

        const size_t n_tok = static_cast<size_t>(CHUNK_B) * T_TOKENS;
        x_std.resize(static_cast<size_t>(CHUNK_B) * width);
        tile_in.resize(static_cast<size_t>(CHUNK_B) * N_TILES * tile_w);
        player_in.resize(static_cast<size_t>(CHUNK_B) * N_PLAYERS * player_w);
        glob_in.resize(static_cast<size_t>(CHUNK_B) * global_w);
        tile_proj.resize(static_cast<size_t>(CHUNK_B) * N_TILES * D_MODEL);
        player_proj.resize(static_cast<size_t>(CHUNK_B) * N_PLAYERS * D_MODEL);
        glob_proj.resize(static_cast<size_t>(CHUNK_B) * D_MODEL);
        h.resize(n_tok * D_MODEL);
        hn.resize(n_tok * D_MODEL);
        qkv.resize(n_tok * 3 * D_MODEL);
        qkv_compact.resize(n_tok * 3 * D_MODEL);
        scores.resize(static_cast<size_t>(CHUNK_B) * HEADS * T_TOKENS * T_TOKENS);
        attn_out.resize(n_tok * D_MODEL);
        ffn.resize(n_tok * FFN_W);
        exp_buf1.resize(static_cast<size_t>(CHUNK_B) * HEADS * N_TILES * N_DYN);
        exp_buf2.resize(static_cast<size_t>(CHUNK_B) * HEADS * N_TILES);
        dyn_probs.resize(static_cast<size_t>(CHUNK_B) * HEADS * N_DYN * T_TOKENS);
    }

    static uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint64_t hval = 14695981039346656037ULL;
        for (size_t i = 0; i < nbytes; ++i) {
            hval ^= static_cast<uint64_t>(p[i]);
            hval *= 1099511628211ULL;
        }
        return hval;
    }

    bool chunk_same_board(const T* xin, int B) const {
        if (B <= 1) return true;
        const T* row0 = xin;
        for (int b = 1; b < B; ++b) {
            const T* rowb = xin + static_cast<size_t>(b) * width;
            for (const Span& sp : tile_spans) {
                if (std::memcmp(row0 + sp.start, rowb + sp.start,
                                static_cast<size_t>(sp.len) * sizeof(T)) != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    const BoardCacheEntry<T>* lookup_or_build_board(const T* row0, int standardize) {
        T* dst = tile_key_tmp.data();
        for (const Span& sp : tile_spans) {
            std::memcpy(dst, row0 + sp.start, static_cast<size_t>(sp.len) * sizeof(T));
            dst += sp.len;
        }
        const size_t key_bytes = static_cast<size_t>(tile_span_total) * sizeof(T);
        uint64_t hval = fnv1a_bytes(tile_key_tmp.data(), key_bytes);
        ++cache_tick;

        int victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (int c = 0; c < BOARD_CACHE_SLOTS; ++c) {
            BoardCacheEntry<T>& entry = board_cache[c];
            if (entry.valid && entry.hash == hval && entry.standardize == standardize &&
                std::memcmp(entry.key_vals.data(), tile_key_tmp.data(), key_bytes) == 0) {
                entry.lru_tick = cache_tick;
                ++cache_hits;
                return &entry;
            }
            if (!entry.valid) {
                victim = c;
                oldest = 0;
            } else if (entry.lru_tick < oldest) {
                oldest = entry.lru_tick;
                victim = c;
            }
        }

        ++cache_misses;
        BoardCacheEntry<T>& slot = board_cache[victim];
        slot.valid = true;
        slot.hash = hval;
        slot.lru_tick = cache_tick;
        slot.standardize = standardize;
        std::memcpy(slot.key_vals.data(), tile_key_tmp.data(), key_bytes);

        // Gather & standardize tile inputs for row 0
        T* tin = tile_in.data();
        const int n_ti = N_TILES * tile_w;
        if (standardize) {
            for (int k = 0; k < n_ti; ++k) {
                int idx = tidx[static_cast<size_t>(k)];
                tin[k] = (row0[idx] - mean[static_cast<size_t>(idx)]) / sd[static_cast<size_t>(idx)];
            }
        } else {
            for (int k = 0; k < n_ti; ++k) tin[k] = row0[tidx[static_cast<size_t>(k)]];
        }

        gemm_t(0, N_TILES, D_MODEL, tile_w, static_cast<T>(1),
               tin, tile_w, tile_wt.data(), D_MODEL, static_cast<T>(0),
               slot.h0_tiles, D_MODEL);
        add_bias_t(slot.h0_tiles, tile_b, N_TILES, D_MODEL);
        for (int j = 0; j < N_TILES * D_MODEL; ++j) slot.h0_tiles[j] += embed[j];

        // Layer-0 LN1 & QKV on the 19 tiles
        const LayerT<T>& ly0 = layers[0];
        T hn_tiles[N_TILES * D_MODEL];
        ln_t(slot.h0_tiles, ly0.ln1_w, ly0.ln1_b, hn_tiles, N_TILES);
        gemm_t(0, N_TILES, 3 * D_MODEL, D_MODEL, static_cast<T>(1),
               hn_tiles, D_MODEL, ly0.qkv_wt, 3 * D_MODEL, static_cast<T>(0),
               slot.qkv0_tiles, 3 * D_MODEL);
        add_bias_t(slot.qkv0_tiles, ly0.qkv_b, N_TILES, 3 * D_MODEL);

        // Precompute exact online-softmax summaries (m_tt, Z_tt, C_tt) for the 19x19 tile block.
        const T inv_s = static_cast<T>(1.0) / std::sqrt(static_cast<T>(HD));
        T S[N_TILES * N_TILES];
        for (int hd = 0; hd < HEADS; ++hd) {
            gemm_t(1, N_TILES, N_TILES, HD, inv_s,
                   slot.qkv0_tiles + hd * HD, 3 * D_MODEL,
                   slot.qkv0_tiles + D_MODEL + hd * HD, 3 * D_MODEL,
                   static_cast<T>(0), S, N_TILES);
            for (int i = 0; i < N_TILES; ++i) {
                T* si = S + i * N_TILES;
                T mx = si[0];
                for (int j = 1; j < N_TILES; ++j) if (si[j] > mx) mx = si[j];
                slot.m_tt[hd * N_TILES + i] = mx;
                for (int j = 0; j < N_TILES; ++j) si[j] -= mx;
            }
            vexp_t(S, N_TILES * N_TILES);
            for (int i = 0; i < N_TILES; ++i) {
                const T* si = S + i * N_TILES;
                T sum = static_cast<T>(0);
                for (int j = 0; j < N_TILES; ++j) sum += si[j];
                slot.Z_tt[hd * N_TILES + i] = sum;
            }
            gemm_t(0, N_TILES, HD, N_TILES, static_cast<T>(1),
                   S, N_TILES,
                   slot.qkv0_tiles + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                   static_cast<T>(0), slot.C_tt + hd * N_TILES * HD, HD);
        }
        return &slot;
    }

    // Run Layers 1..2 (full) and Layer 3 (global token 23 only) + final norm/head.
    void run_layers_1_to_head(int B, T* out) {
        const int N = B * T_TOKENS;
        const T inv_s = static_cast<T>(1.0) / std::sqrt(static_cast<T>(HD));
        const int tot_sc = B * HEADS * T_TOKENS * T_TOKENS;

        for (int l = 1; l < LAYERS - 1; ++l) {
            const LayerT<T>& ly = layers[l];
            ln_t(h.data(), ly.ln1_w, ly.ln1_b, hn.data(), N);
            gemm_t(0, N, 3 * D_MODEL, D_MODEL, static_cast<T>(1),
                   hn.data(), D_MODEL, ly.qkv_wt, 3 * D_MODEL, static_cast<T>(0),
                   qkv.data(), 3 * D_MODEL);
            add_bias_t(qkv.data(), ly.qkv_b, N, 3 * D_MODEL);

            for (int b = 0; b < B; ++b) {
                const T* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    gemm_t(1, T_TOKENS, T_TOKENS, HD, inv_s,
                           base + hd * HD, 3 * D_MODEL,
                           base + D_MODEL + hd * HD, 3 * D_MODEL,
                           static_cast<T>(0),
                           scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                           T_TOKENS);
                }
            }
            for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
                T* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
                T mx = sr[0];
                for (int j = 1; j < T_TOKENS; ++j) if (sr[j] > mx) mx = sr[j];
                for (int j = 0; j < T_TOKENS; ++j) sr[j] -= mx;
            }
            vexp_t(scores.data(), tot_sc);
            for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
                T* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
                T s = static_cast<T>(0);
                for (int j = 0; j < T_TOKENS; ++j) s += sr[j];
                T inv = static_cast<T>(1.0) / s;
                for (int j = 0; j < T_TOKENS; ++j) sr[j] *= inv;
            }
            for (int b = 0; b < B; ++b) {
                const T* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
                T* ob = attn_out.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    gemm_t(0, T_TOKENS, HD, T_TOKENS, static_cast<T>(1),
                           scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                           T_TOKENS,
                           base + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                           static_cast<T>(0), ob + hd * HD, D_MODEL);
                }
            }
            add_bias_t(h.data(), ly.out_b, N, D_MODEL);
            gemm_t(0, N, D_MODEL, D_MODEL, static_cast<T>(1),
                   attn_out.data(), D_MODEL, ly.out_wt, D_MODEL, static_cast<T>(1),
                   h.data(), D_MODEL);

            ln_t(h.data(), ly.ln2_w, ly.ln2_b, hn.data(), N);
            gemm_t(0, N, FFN_W, D_MODEL, static_cast<T>(1),
                   hn.data(), D_MODEL, ly.f1_wt, FFN_W, static_cast<T>(0),
                   ffn.data(), FFN_W);
            bias_relu_t(ffn.data(), ly.f1_b, N, FFN_W);
            add_bias_t(h.data(), ly.f2_b, N, D_MODEL);
            gemm_t(0, N, D_MODEL, FFN_W, static_cast<T>(1),
                   ffn.data(), FFN_W, ly.f2_wt, D_MODEL, static_cast<T>(1),
                   h.data(), D_MODEL);
        }

        // Layer 3: global token (index 23) only.
        {
            const LayerT<T>& ly = layers[LAYERS - 1];
            ln_t(h.data(), ly.ln1_w, ly.ln1_b, hn.data(), N);
            // KV for all N tokens [N, 2*D]
            gemm_t(0, N, 2 * D_MODEL, D_MODEL, static_cast<T>(1),
                   hn.data(), D_MODEL, ly.qkv_wt + D_MODEL, 3 * D_MODEL,
                   static_cast<T>(0), qkv.data(), 2 * D_MODEL);
            add_bias_t(qkv.data(), ly.qkv_b + D_MODEL, N, 2 * D_MODEL);

            // Q for token 23 only [B, D]
            T* g_hn = attn_out.data();
            T* g_q = ffn.data();
            for (int b = 0; b < B; ++b) {
                std::memcpy(g_hn + static_cast<size_t>(b) * D_MODEL,
                            hn.data() + (static_cast<size_t>(b) * T_TOKENS + (T_TOKENS - 1)) * D_MODEL,
                            D_MODEL * sizeof(T));
            }
            gemm_t(0, B, D_MODEL, D_MODEL, static_cast<T>(1),
                   g_hn, D_MODEL, ly.qkv_wt, 3 * D_MODEL,
                   static_cast<T>(0), g_q, D_MODEL);
            add_bias_t(g_q, ly.qkv_b, B, D_MODEL);

            const int tot3 = B * HEADS * T_TOKENS;
            for (int b = 0; b < B; ++b) {
                const T* kv = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 2 * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    const T* q = g_q + static_cast<size_t>(b) * D_MODEL + hd * HD;
                    T* sc = scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS;
                    for (int t = 0; t < T_TOKENS; ++t) {
                        const T* kt = kv + static_cast<size_t>(t) * 2 * D_MODEL + hd * HD;
                        T dot = static_cast<T>(0);
                        for (int j = 0; j < HD; ++j) dot += q[j] * kt[j];
                        sc[t] = dot * inv_s;
                    }
                    T mx = sc[0];
                    for (int t = 1; t < T_TOKENS; ++t) if (sc[t] > mx) mx = sc[t];
                    for (int t = 0; t < T_TOKENS; ++t) sc[t] -= mx;
                }
            }
            vexp_t(scores.data(), tot3);

            T* g_aout = hn.data(); // [B, D]
            for (int b = 0; b < B; ++b) {
                const T* kv = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 2 * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    const T* sc = scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS;
                    T sum = static_cast<T>(0);
                    for (int t = 0; t < T_TOKENS; ++t) sum += sc[t];
                    T inv = static_cast<T>(1.0) / sum;
                    T* dst = g_aout + static_cast<size_t>(b) * D_MODEL + hd * HD;
                    std::memset(dst, 0, HD * sizeof(T));
                    for (int t = 0; t < T_TOKENS; ++t) {
                        T w = sc[t] * inv;
                        const T* vt = kv + static_cast<size_t>(t) * 2 * D_MODEL + D_MODEL + hd * HD;
                        for (int j = 0; j < HD; ++j) dst[j] += w * vt[j];
                    }
                }
            }

            T* g_h = attn_out.data(); // [B, D]
            for (int b = 0; b < B; ++b) {
                std::memcpy(g_h + static_cast<size_t>(b) * D_MODEL,
                            h.data() + (static_cast<size_t>(b) * T_TOKENS + (T_TOKENS - 1)) * D_MODEL,
                            D_MODEL * sizeof(T));
            }
            add_bias_t(g_h, ly.out_b, B, D_MODEL);
            gemm_t(0, B, D_MODEL, D_MODEL, static_cast<T>(1),
                   g_aout, D_MODEL, ly.out_wt, D_MODEL, static_cast<T>(1),
                   g_h, D_MODEL);
            ln_t(g_h, ly.ln2_w, ly.ln2_b, g_aout, B);
            gemm_t(0, B, FFN_W, D_MODEL, static_cast<T>(1),
                   g_aout, D_MODEL, ly.f1_wt, FFN_W, static_cast<T>(0),
                   ffn.data(), FFN_W);
            bias_relu_t(ffn.data(), ly.f1_b, B, FFN_W);
            add_bias_t(g_h, ly.f2_b, B, D_MODEL);
            gemm_t(0, B, D_MODEL, FFN_W, static_cast<T>(1),
                   ffn.data(), FFN_W, ly.f2_wt, D_MODEL, static_cast<T>(1),
                   g_h, D_MODEL);

            ln_t(g_h, norm_w, norm_b, g_aout, B);
            for (int b = 0; b < B; ++b) {
                const T* nr = g_aout + static_cast<size_t>(b) * D_MODEL;
                T acc = head_b;
                for (int j = 0; j < D_MODEL; ++j) acc += nr[j] * head_w[j];
                out[b] = acc;
            }
        }
    }

    // Fast static-board Layer-0 online-softmax path (all B rows share exact tile inputs).
    void run_chunk_static_board(const T* xin, int B, int standardize, T* out) {
        const BoardCacheEntry<T>* bc = lookup_or_build_board(xin, standardize);
        const int N = B * T_TOKENS;
        const T inv_s = static_cast<T>(1.0) / std::sqrt(static_cast<T>(HD));

        // Gather & standardize only player (4 * player_w) and global (global_w) tokens!
        const int np = N_PLAYERS * player_w;
        for (int b = 0; b < B; ++b) {
            const T* xr = xin + static_cast<size_t>(b) * width;
            T* pi = player_in.data() + static_cast<size_t>(b) * np;
            T* gi = glob_in.data() + static_cast<size_t>(b) * global_w;
            if (standardize) {
                for (int k = 0; k < np; ++k) {
                    int idx = pidx[static_cast<size_t>(k)];
                    pi[k] = (xr[idx] - mean[static_cast<size_t>(idx)]) / sd[static_cast<size_t>(idx)];
                }
                for (int k = 0; k < global_w; ++k) {
                    int idx = gidx[static_cast<size_t>(k)];
                    gi[k] = (xr[idx] - mean[static_cast<size_t>(idx)]) / sd[static_cast<size_t>(idx)];
                }
            } else {
                for (int k = 0; k < np; ++k) pi[k] = xr[pidx[static_cast<size_t>(k)]];
                for (int k = 0; k < global_w; ++k) gi[k] = xr[gidx[static_cast<size_t>(k)]];
            }
        }

        gemm_t(0, B * N_PLAYERS, D_MODEL, player_w, static_cast<T>(1),
               player_in.data(), player_w, player_wt.data(), D_MODEL,
               static_cast<T>(0), player_proj.data(), D_MODEL);
        add_bias_t(player_proj.data(), player_b, B * N_PLAYERS, D_MODEL);
        gemm_t(0, B, D_MODEL, global_w, static_cast<T>(1),
               glob_in.data(), global_w, glob_wt.data(), D_MODEL,
               static_cast<T>(0), glob_proj.data(), D_MODEL);
        add_bias_t(glob_proj.data(), glob_b, B, D_MODEL);

        // Assemble h0 [B, 24, D] and packed dynamic tokens h_dyn [B*5, D]
        T* h_dyn = attn_out.data();
        const T* emb_dyn = embed + N_TILES * D_MODEL;
        for (int b = 0; b < B; ++b) {
            T* hb = h.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            std::memcpy(hb, bc->h0_tiles, N_TILES * D_MODEL * sizeof(T));
            T* hdyn_dst = hb + N_TILES * D_MODEL;
            std::memcpy(hdyn_dst, player_proj.data() + static_cast<size_t>(b) * N_PLAYERS * D_MODEL,
                        N_PLAYERS * D_MODEL * sizeof(T));
            std::memcpy(hdyn_dst + N_PLAYERS * D_MODEL, glob_proj.data() + static_cast<size_t>(b) * D_MODEL,
                        D_MODEL * sizeof(T));
            T* pack_dst = h_dyn + static_cast<size_t>(b) * N_DYN * D_MODEL;
            for (int j = 0; j < N_DYN * D_MODEL; ++j) {
                T v = hdyn_dst[j] + emb_dyn[j];
                hdyn_dst[j] = v;
                pack_dst[j] = v;
            }
        }

        // Layer 0: LN1 + QKV only for the 5 dynamic tokens per row
        const LayerT<T>& ly0 = layers[0];
        ln_t(h_dyn, ly0.ln1_w, ly0.ln1_b, hn.data(), B * N_DYN);
        T* qkv_dyn = qkv.data(); // [B * 5, 3 * D]
        gemm_t(0, B * N_DYN, 3 * D_MODEL, D_MODEL, static_cast<T>(1),
               hn.data(), D_MODEL, ly0.qkv_wt, 3 * D_MODEL,
               static_cast<T>(0), qkv_dyn, 3 * D_MODEL);
        add_bias_t(qkv_dyn, ly0.qkv_b, B * N_DYN, 3 * D_MODEL);

        // Batched cross-scores across all B rows:
        // S_tp[hd, b, 5, 19] = K_dyn @ Q_tile^T
        // S_pt[hd, b, 5, 19] = Q_dyn @ K_tile^T
        const size_t cross_stride = static_cast<size_t>(B) * N_DYN * N_TILES;
        T* S_tp = scores.data();
        T* S_pt = S_tp + static_cast<size_t>(HEADS) * cross_stride;
        for (int hd = 0; hd < HEADS; ++hd) {
            gemm_t(1, B * N_DYN, N_TILES, HD, inv_s,
                   qkv_dyn + D_MODEL + hd * HD, 3 * D_MODEL,
                   bc->qkv0_tiles + hd * HD, 3 * D_MODEL,
                   static_cast<T>(0), S_tp + static_cast<size_t>(hd) * cross_stride, N_TILES);
            gemm_t(1, B * N_DYN, N_TILES, HD, inv_s,
                   qkv_dyn + hd * HD, 3 * D_MODEL,
                   bc->qkv0_tiles + D_MODEL + hd * HD, 3 * D_MODEL,
                   static_cast<T>(0), S_pt + static_cast<size_t>(hd) * cross_stride, N_TILES);
        }

        // Prepare batched exponents for all (b, hd):
        //  - exp_buf1: [B * HEADS * 19 * 5] dynamic tile-to-dyn scores (s - m)
        //  - exp_buf2: [B * HEADS * 19]     static rescale (m_tt - m)
        //  - dyn_probs:[HEADS * B * 5 * 24] dynamic query rows (shifted by row max)
        for (int b = 0; b < B; ++b) {
            const T* qd_b = qkv_dyn + static_cast<size_t>(b) * N_DYN * 3 * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                const T* stp_b = S_tp + (static_cast<size_t>(hd) * B + b) * N_DYN * N_TILES;
                const T* spt_b = S_pt + (static_cast<size_t>(hd) * B + b) * N_DYN * N_TILES;
                const T* m_tt = bc->m_tt + hd * N_TILES;
                T* e1 = exp_buf1.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES * N_DYN;
                T* e2 = exp_buf2.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES;
                for (int i = 0; i < N_TILES; ++i) {
                    T s0 = stp_b[0 * N_TILES + i];
                    T s1 = stp_b[1 * N_TILES + i];
                    T s2 = stp_b[2 * N_TILES + i];
                    T s3 = stp_b[3 * N_TILES + i];
                    T s4 = stp_b[4 * N_TILES + i];
                    T m = m_tt[i];
                    if (s0 > m) m = s0;
                    if (s1 > m) m = s1;
                    if (s2 > m) m = s2;
                    if (s3 > m) m = s3;
                    if (s4 > m) m = s4;
                    e2[i] = m_tt[i] - m;
                    e1[i * 5 + 0] = s0 - m;
                    e1[i * 5 + 1] = s1 - m;
                    e1[i * 5 + 2] = s2 - m;
                    e1[i * 5 + 3] = s3 - m;
                    e1[i * 5 + 4] = s4 - m;
                }

                // Dynamic queries [5, 24] = [S_pt (5x19), S_dd (5x5)]
                T* dp_h = dyn_probs.data() + (static_cast<size_t>(hd) * B + b) * N_DYN * T_TOKENS;
                for (int i = 0; i < N_DYN; ++i) {
                    T* row = dp_h + i * T_TOKENS;
                    std::memcpy(row, spt_b + i * N_TILES, N_TILES * sizeof(T));
                    const T* qi = qd_b + i * 3 * D_MODEL + hd * HD;
                    for (int j = 0; j < N_DYN; ++j) {
                        const T* kj = qd_b + j * 3 * D_MODEL + D_MODEL + hd * HD;
                        T dot = static_cast<T>(0);
                        for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                        row[N_TILES + j] = dot * inv_s;
                    }
                    T mx = row[0];
                    for (int j = 1; j < T_TOKENS; ++j) if (row[j] > mx) mx = row[j];
                    for (int j = 0; j < T_TOKENS; ++j) row[j] -= mx;
                }
            }
        }

        // 3 batched vexp calls for the entire chunk!
        vexp_t(exp_buf1.data(), B * HEADS * N_TILES * N_DYN);
        vexp_t(exp_buf2.data(), B * HEADS * N_TILES);
        vexp_t(dyn_probs.data(), B * HEADS * N_DYN * T_TOKENS);

        // Normalize dynamic query softmax rows
        for (int r = 0; r < B * HEADS * N_DYN; ++r) {
            T* row = dyn_probs.data() + static_cast<size_t>(r) * T_TOKENS;
            T sum = static_cast<T>(0);
            for (int j = 0; j < T_TOKENS; ++j) sum += row[j];
            T inv = static_cast<T>(1.0) / sum;
            for (int j = 0; j < T_TOKENS; ++j) row[j] *= inv;
        }

        // Batched dynamic-query -> tile-value contraction: [B*5, 19] @ V_tile [19, 32] -> [B*5, 32]
        // Reuse hn [B*5, D] (contiguous per head? Store into ffn [HEADS, B*5, HD]).
        T* dyn_tile_av = ffn.data();
        for (int hd = 0; hd < HEADS; ++hd) {
            gemm_t(0, B * N_DYN, HD, N_TILES, static_cast<T>(1),
                   dyn_probs.data() + static_cast<size_t>(hd) * B * N_DYN * T_TOKENS, T_TOKENS,
                   bc->qkv0_tiles + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                   static_cast<T>(0),
                   dyn_tile_av + static_cast<size_t>(hd) * B * N_DYN * HD, HD);
        }

        // Combine tile queries (online-softmax rescale) + dynamic queries (tile_av + 5x5 dyn_av)
        for (int b = 0; b < B; ++b) {
            const T* qd_b = qkv_dyn + static_cast<size_t>(b) * N_DYN * 3 * D_MODEL;
            T* ob = attn_out.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                const T* Z_tt = bc->Z_tt + hd * N_TILES;
                const T* C_tt = bc->C_tt + hd * N_TILES * HD;
                const T* e1 = exp_buf1.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES * N_DYN;
                const T* e2 = exp_buf2.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES;
                const T* v0 = qd_b + 0 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const T* v1 = qd_b + 1 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const T* v2 = qd_b + 2 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const T* v3 = qd_b + 3 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const T* v4 = qd_b + 4 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;

                for (int i = 0; i < N_TILES; ++i) {
                    T a = e2[i];
                    T w0 = e1[i * 5 + 0], w1 = e1[i * 5 + 1], w2 = e1[i * 5 + 2],
                      w3 = e1[i * 5 + 3], w4 = e1[i * 5 + 4];
                    T invZ = static_cast<T>(1.0) / (a * Z_tt[i] + w0 + w1 + w2 + w3 + w4);
                    T ca = a * invZ, cw0 = w0 * invZ, cw1 = w1 * invZ,
                      cw2 = w2 * invZ, cw3 = w3 * invZ, cw4 = w4 * invZ;
                    const T* ct = C_tt + i * HD;
                    T* dst = ob + i * D_MODEL + hd * HD;
                    for (int j = 0; j < HD; ++j) {
                        dst[j] = ca * ct[j] + cw0 * v0[j] + cw1 * v1[j] +
                                 cw2 * v2[j] + cw3 * v3[j] + cw4 * v4[j];
                    }
                }

                // Dynamic queries 19..23
                const T* dp_h = dyn_probs.data() + (static_cast<size_t>(hd) * B + b) * N_DYN * T_TOKENS;
                const T* dt_av = dyn_tile_av + (static_cast<size_t>(hd) * B + b) * N_DYN * HD;
                for (int i = 0; i < N_DYN; ++i) {
                    const T* w = dp_h + i * T_TOKENS + N_TILES;
                    const T* base_av = dt_av + i * HD;
                    T* dst = ob + (N_TILES + i) * D_MODEL + hd * HD;
                    T w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
                    for (int j = 0; j < HD; ++j) {
                        dst[j] = base_av[j] + w0 * v0[j] + w1 * v1[j] +
                                 w2 * v2[j] + w3 * v3[j] + w4 * v4[j];
                    }
                }
            }
        }

        // Layer 0 Out + LN2 + FFN
        add_bias_t(h.data(), ly0.out_b, N, D_MODEL);
        gemm_t(0, N, D_MODEL, D_MODEL, static_cast<T>(1),
               attn_out.data(), D_MODEL, ly0.out_wt, D_MODEL, static_cast<T>(1),
               h.data(), D_MODEL);
        ln_t(h.data(), ly0.ln2_w, ly0.ln2_b, hn.data(), N);
        gemm_t(0, N, FFN_W, D_MODEL, static_cast<T>(1),
               hn.data(), D_MODEL, ly0.f1_wt, FFN_W, static_cast<T>(0),
               ffn.data(), FFN_W);
        bias_relu_t(ffn.data(), ly0.f1_b, N, FFN_W);
        add_bias_t(h.data(), ly0.f2_b, N, D_MODEL);
        gemm_t(0, N, D_MODEL, FFN_W, static_cast<T>(1),
               ffn.data(), FFN_W, ly0.f2_wt, D_MODEL, static_cast<T>(1),
               h.data(), D_MODEL);

        run_layers_1_to_head(B, out);
    }

    // Mixed-board chunk path: per-tile deduplication before tile_proj & Layer-0 LN1/QKV + Layer-3 global only.
    void run_chunk_mixed_board(const T* xin, int B, int standardize, T* out) {
        const int N = B * T_TOKENS;
        const T* xuse = xin;
        if (standardize) {
            for (int b = 0; b < B; ++b) {
                const T* xr = xin + static_cast<size_t>(b) * width;
                T* yr = x_std.data() + static_cast<size_t>(b) * width;
                for (int j = 0; j < width; ++j) {
                    yr[j] = (xr[j] - mean[static_cast<size_t>(j)]) / sd[static_cast<size_t>(j)];
                }
            }
            xuse = x_std.data();
        }

        // Gather & deduplicate tile tokens per position t (exact memcmp against b=0 and most recent).
        int recent[N_TILES];
        int tile_map[CHUNK_B * N_TILES];
        int tile_pos_of[CHUNK_B * N_TILES]; // which tile position t (0..18) each unique tile belongs to
        int uniq_tiles = 0;
        const size_t tile_bytes = static_cast<size_t>(tile_w) * sizeof(T);
        const int np = N_PLAYERS * player_w;

        for (int b = 0; b < B; ++b) {
            const T* xb = xuse + static_cast<size_t>(b) * width;
            for (int t = 0; t < N_TILES; ++t) {
                T* dst = tile_in.data() + static_cast<size_t>(uniq_tiles) * tile_w;
                const int32_t* idx = tidx.data() + static_cast<size_t>(t) * tile_w;
                for (int k = 0; k < tile_w; ++k) dst[k] = xb[idx[k]];
                int pos = uniq_tiles;
                if (b > 0) {
                    if (std::memcmp(dst, tile_in.data() + static_cast<size_t>(recent[t]) * tile_w, tile_bytes) == 0) {
                        pos = recent[t];
                    } else if (recent[t] != t &&
                               std::memcmp(dst, tile_in.data() + static_cast<size_t>(t) * tile_w, tile_bytes) == 0) {
                        pos = t;
                    }
                }
                if (pos == uniq_tiles) {
                    recent[t] = uniq_tiles;
                    tile_pos_of[uniq_tiles] = t;
                    ++uniq_tiles;
                }
                tile_map[b * N_TILES + t] = pos;
            }
            T* pi = player_in.data() + static_cast<size_t>(b) * np;
            for (int k = 0; k < np; ++k) pi[k] = xb[pidx[static_cast<size_t>(k)]];
            T* gi = glob_in.data() + static_cast<size_t>(b) * global_w;
            for (int k = 0; k < global_w; ++k) gi[k] = xb[gidx[static_cast<size_t>(k)]];
        }

        // Project only unique tiles + all player/global tokens.
        gemm_t(0, uniq_tiles, D_MODEL, tile_w, static_cast<T>(1),
               tile_in.data(), tile_w, tile_wt.data(), D_MODEL,
               static_cast<T>(0), tile_proj.data(), D_MODEL);
        add_bias_t(tile_proj.data(), tile_b, uniq_tiles, D_MODEL);
        // Add position+type embedding directly into each unique tile (each unique slot has fixed tile_pos_of[u]).
        for (int u = 0; u < uniq_tiles; ++u) {
            T* dst = tile_proj.data() + static_cast<size_t>(u) * D_MODEL;
            const T* emb = embed + static_cast<size_t>(tile_pos_of[u]) * D_MODEL;
            for (int j = 0; j < D_MODEL; ++j) dst[j] += emb[j];
        }

        gemm_t(0, B * N_PLAYERS, D_MODEL, player_w, static_cast<T>(1),
               player_in.data(), player_w, player_wt.data(), D_MODEL,
               static_cast<T>(0), player_proj.data(), D_MODEL);
        add_bias_t(player_proj.data(), player_b, B * N_PLAYERS, D_MODEL);
        gemm_t(0, B, D_MODEL, global_w, static_cast<T>(1),
               glob_in.data(), global_w, glob_wt.data(), D_MODEL,
               static_cast<T>(0), glob_proj.data(), D_MODEL);
        add_bias_t(glob_proj.data(), glob_b, B, D_MODEL);

        // Pack unique tiles + B*5 dynamic tokens contiguously into attn_out [M_uniq, D] for Layer-0 LN1+QKV,
        // and scatter h0 into h [B, 24, D].
        const int M_uniq = uniq_tiles + B * N_DYN;
        T* uniq_h = attn_out.data();
        std::memcpy(uniq_h, tile_proj.data(), static_cast<size_t>(uniq_tiles) * D_MODEL * sizeof(T));
        const T* emb_dyn = embed + N_TILES * D_MODEL;
        for (int b = 0; b < B; ++b) {
            T* hb = h.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            for (int t = 0; t < N_TILES; ++t) {
                std::memcpy(hb + static_cast<size_t>(t) * D_MODEL,
                            tile_proj.data() + static_cast<size_t>(tile_map[b * N_TILES + t]) * D_MODEL,
                            D_MODEL * sizeof(T));
            }
            T* hdyn = hb + N_TILES * D_MODEL;
            std::memcpy(hdyn, player_proj.data() + static_cast<size_t>(b) * N_PLAYERS * D_MODEL,
                        N_PLAYERS * D_MODEL * sizeof(T));
            std::memcpy(hdyn + N_PLAYERS * D_MODEL, glob_proj.data() + static_cast<size_t>(b) * D_MODEL,
                        D_MODEL * sizeof(T));
            T* pack_dst = uniq_h + static_cast<size_t>(uniq_tiles + b * N_DYN) * D_MODEL;
            for (int j = 0; j < N_DYN * D_MODEL; ++j) {
                T v = hdyn[j] + emb_dyn[j];
                hdyn[j] = v;
                pack_dst[j] = v;
            }
        }

        // Layer 0: LN1 + QKV only on M_uniq tokens, then scatter into qkv [B, 24, 3*D].
        const LayerT<T>& ly0 = layers[0];
        ln_t(uniq_h, ly0.ln1_w, ly0.ln1_b, hn.data(), M_uniq);
        T* qkv_c = qkv_compact.data();
        gemm_t(0, M_uniq, 3 * D_MODEL, D_MODEL, static_cast<T>(1),
               hn.data(), D_MODEL, ly0.qkv_wt, 3 * D_MODEL,
               static_cast<T>(0), qkv_c, 3 * D_MODEL);
        add_bias_t(qkv_c, ly0.qkv_b, M_uniq, 3 * D_MODEL);

        for (int b = 0; b < B; ++b) {
            T* qb = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
            for (int t = 0; t < N_TILES; ++t) {
                std::memcpy(qb + static_cast<size_t>(t) * 3 * D_MODEL,
                            qkv_c + static_cast<size_t>(tile_map[b * N_TILES + t]) * 3 * D_MODEL,
                            3 * D_MODEL * sizeof(T));
            }
            std::memcpy(qb + static_cast<size_t>(N_TILES) * 3 * D_MODEL,
                        qkv_c + static_cast<size_t>(uniq_tiles + b * N_DYN) * 3 * D_MODEL,
                        static_cast<size_t>(N_DYN) * 3 * D_MODEL * sizeof(T));
        }

        // Layer 0 full attention + Out + LN2 + FFN
        const T inv_s = static_cast<T>(1.0) / std::sqrt(static_cast<T>(HD));
        const int tot_sc = B * HEADS * T_TOKENS * T_TOKENS;
        for (int b = 0; b < B; ++b) {
            const T* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                gemm_t(1, T_TOKENS, T_TOKENS, HD, inv_s,
                       base + hd * HD, 3 * D_MODEL,
                       base + D_MODEL + hd * HD, 3 * D_MODEL,
                       static_cast<T>(0),
                       scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                       T_TOKENS);
            }
        }
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            T* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
            T mx = sr[0];
            for (int j = 1; j < T_TOKENS; ++j) if (sr[j] > mx) mx = sr[j];
            for (int j = 0; j < T_TOKENS; ++j) sr[j] -= mx;
        }
        vexp_t(scores.data(), tot_sc);
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            T* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
            T s = static_cast<T>(0);
            for (int j = 0; j < T_TOKENS; ++j) s += sr[j];
            T inv = static_cast<T>(1.0) / s;
            for (int j = 0; j < T_TOKENS; ++j) sr[j] *= inv;
        }
        for (int b = 0; b < B; ++b) {
            const T* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
            T* ob = attn_out.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                gemm_t(0, T_TOKENS, HD, T_TOKENS, static_cast<T>(1),
                       scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                       T_TOKENS,
                       base + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                       static_cast<T>(0), ob + hd * HD, D_MODEL);
            }
        }
        add_bias_t(h.data(), ly0.out_b, N, D_MODEL);
        gemm_t(0, N, D_MODEL, D_MODEL, static_cast<T>(1),
               attn_out.data(), D_MODEL, ly0.out_wt, D_MODEL, static_cast<T>(1),
               h.data(), D_MODEL);
        ln_t(h.data(), ly0.ln2_w, ly0.ln2_b, hn.data(), N);
        gemm_t(0, N, FFN_W, D_MODEL, static_cast<T>(1),
               hn.data(), D_MODEL, ly0.f1_wt, FFN_W, static_cast<T>(0),
               ffn.data(), FFN_W);
        bias_relu_t(ffn.data(), ly0.f1_b, N, FFN_W);
        add_bias_t(h.data(), ly0.f2_b, N, D_MODEL);
        gemm_t(0, N, D_MODEL, FFN_W, static_cast<T>(1),
               ffn.data(), FFN_W, ly0.f2_wt, D_MODEL, static_cast<T>(1),
               h.data(), D_MODEL);

        run_layers_1_to_head(B, out);
    }

    void forward(const T* xin, int B, int standardize, int use_static_cache, T* out) {
        for (int s = 0; s < B; s += CHUNK_B) {
            int c = (B - s < CHUNK_B) ? (B - s) : CHUNK_B;
            const T* xchunk = xin + static_cast<size_t>(s) * width;
            if (use_static_cache && chunk_same_board(xchunk, c)) {
                run_chunk_static_board(xchunk, c, standardize, out + s);
            } else {
                run_chunk_mixed_board(xchunk, c, standardize, out + s);
            }
        }
    }
};

template <typename T>
TilesV3Engine<T>* create_engine_impl(
    int width, int tile_w, int player_w, int global_w,
    const int32_t* tidx, const int32_t* pidx, const int32_t* gidx,
    const T* mean, const T* sd, const T* embed,
    const T* tile_wt, const T* tile_b,
    const T* player_wt, const T* player_b,
    const T* glob_wt, const T* glob_b,
    const T* const* ln1_w, const T* const* ln1_b,
    const T* const* qkv_wt, const T* const* qkv_b,
    const T* const* out_wt, const T* const* out_b,
    const T* const* ln2_w, const T* const* ln2_b,
    const T* const* f1_wt, const T* const* f1_b,
    const T* const* f2_wt, const T* const* f2_b,
    const T* norm_w, const T* norm_b,
    const T* head_w, T head_b
) {
    if (width <= 0 || tile_w <= 0 || player_w <= 0 || global_w <= 0) return nullptr;
    auto* e = new TilesV3Engine<T>();
    e->width = width;
    e->tile_w = tile_w;
    e->player_w = player_w;
    e->global_w = global_w;
    e->tidx.assign(tidx, tidx + N_TILES * tile_w);
    e->pidx.assign(pidx, pidx + N_PLAYERS * player_w);
    e->gidx.assign(gidx, gidx + global_w);
    for (int32_t idx : e->tidx) if (idx < 0 || idx >= width) { delete e; return nullptr; }
    for (int32_t idx : e->pidx) if (idx < 0 || idx >= width) { delete e; return nullptr; }
    for (int32_t idx : e->gidx) if (idx < 0 || idx >= width) { delete e; return nullptr; }

    e->mean.assign(mean, mean + width);
    e->sd.assign(sd, sd + width);
    std::memcpy(e->embed, embed, sizeof(e->embed));
    e->tile_wt.assign(tile_wt, tile_wt + static_cast<size_t>(tile_w) * D_MODEL);
    std::memcpy(e->tile_b, tile_b, sizeof(e->tile_b));
    e->player_wt.assign(player_wt, player_wt + static_cast<size_t>(player_w) * D_MODEL);
    std::memcpy(e->player_b, player_b, sizeof(e->player_b));
    e->glob_wt.assign(glob_wt, glob_wt + static_cast<size_t>(global_w) * D_MODEL);
    std::memcpy(e->glob_b, glob_b, sizeof(e->glob_b));

    for (int l = 0; l < LAYERS; ++l) {
        LayerT<T>& ly = e->layers[l];
        std::memcpy(ly.ln1_w, ln1_w[l], sizeof(ly.ln1_w));
        std::memcpy(ly.ln1_b, ln1_b[l], sizeof(ly.ln1_b));
        std::memcpy(ly.qkv_wt, qkv_wt[l], sizeof(ly.qkv_wt));
        std::memcpy(ly.qkv_b, qkv_b[l], sizeof(ly.qkv_b));
        std::memcpy(ly.out_wt, out_wt[l], sizeof(ly.out_wt));
        std::memcpy(ly.out_b, out_b[l], sizeof(ly.out_b));
        std::memcpy(ly.ln2_w, ln2_w[l], sizeof(ly.ln2_w));
        std::memcpy(ly.ln2_b, ln2_b[l], sizeof(ly.ln2_b));
        std::memcpy(ly.f1_wt, f1_wt[l], sizeof(ly.f1_wt));
        std::memcpy(ly.f1_b, f1_b[l], sizeof(ly.f1_b));
        std::memcpy(ly.f2_wt, f2_wt[l], sizeof(ly.f2_wt));
        std::memcpy(ly.f2_b, f2_b[l], sizeof(ly.f2_b));
    }
    std::memcpy(e->norm_w, norm_w, sizeof(e->norm_w));
    std::memcpy(e->norm_b, norm_b, sizeof(e->norm_b));
    std::memcpy(e->head_w, head_w, sizeof(e->head_w));
    e->head_b = head_b;

    e->init_spans_and_ws();
    return e;
}

}  // namespace

extern "C" {

int v3_accel_has_accelerate() { return V3_HAS_ACCELERATE; }
int v3_accel_has_neon() { return V3_HAS_NEON; }

void v3_extend_f64_to_f64(
    const double* x2, int n,
    const int32_t* nbr, const int32_t* nbe, const int32_t* e_u, const int32_t* e_v,
    const uint64_t* v_adj, const double* ctx_played,
    int phase_idx, int is_setup, int is_setup_road, int is_setup_settlement,
    int pending_vertex, int rolled, int played_dev, int free_roads,
    int has_root, const double* root_own, double root_knights,
    const double* ctx_bought,
    int has_offer, int offer_prop, int offer_rec,
    const double* offer_give, const double* offer_want,
    double* out
) {
    extend_v3_impl<double, double>(
        x2, n, nbr, nbe, e_u, e_v, v_adj, ctx_played,
        phase_idx, is_setup, is_setup_road, is_setup_settlement,
        pending_vertex, rolled, played_dev, free_roads,
        has_root, root_own, root_knights, ctx_bought,
        has_offer, offer_prop, offer_rec, offer_give, offer_want, out);
}

void v3_extend_f64_to_f32(
    const double* x2, int n,
    const int32_t* nbr, const int32_t* nbe, const int32_t* e_u, const int32_t* e_v,
    const uint64_t* v_adj, const double* ctx_played,
    int phase_idx, int is_setup, int is_setup_road, int is_setup_settlement,
    int pending_vertex, int rolled, int played_dev, int free_roads,
    int has_root, const double* root_own, double root_knights,
    const double* ctx_bought,
    int has_offer, int offer_prop, int offer_rec,
    const double* offer_give, const double* offer_want,
    float* out
) {
    extend_v3_impl<double, float>(
        x2, n, nbr, nbe, e_u, e_v, v_adj, ctx_played,
        phase_idx, is_setup, is_setup_road, is_setup_settlement,
        pending_vertex, rolled, played_dev, free_roads,
        has_root, root_own, root_knights, ctx_bought,
        has_offer, offer_prop, offer_rec, offer_give, offer_want, out);
}

void v3_extend_f32_to_f32(
    const float* x2, int n,
    const int32_t* nbr, const int32_t* nbe, const int32_t* e_u, const int32_t* e_v,
    const uint64_t* v_adj, const double* ctx_played,
    int phase_idx, int is_setup, int is_setup_road, int is_setup_settlement,
    int pending_vertex, int rolled, int played_dev, int free_roads,
    int has_root, const double* root_own, double root_knights,
    const double* ctx_bought,
    int has_offer, int offer_prop, int offer_rec,
    const double* offer_give, const double* offer_want,
    float* out
) {
    extend_v3_impl<float, float>(
        x2, n, nbr, nbe, e_u, e_v, v_adj, ctx_played,
        phase_idx, is_setup, is_setup_road, is_setup_settlement,
        pending_vertex, rolled, played_dev, free_roads,
        has_root, root_own, root_knights, ctx_bought,
        has_offer, offer_prop, offer_rec, offer_give, offer_want, out);
}

void* v3_engine_create_f32(
    int width, int tile_w, int player_w, int global_w,
    const int32_t* tidx, const int32_t* pidx, const int32_t* gidx,
    const float* mean, const float* sd, const float* embed,
    const float* tile_wt, const float* tile_b,
    const float* player_wt, const float* player_b,
    const float* glob_wt, const float* glob_b,
    const float* const* ln1_w, const float* const* ln1_b,
    const float* const* qkv_wt, const float* const* qkv_b,
    const float* const* out_wt, const float* const* out_b,
    const float* const* ln2_w, const float* const* ln2_b,
    const float* const* f1_wt, const float* const* f1_b,
    const float* const* f2_wt, const float* const* f2_b,
    const float* norm_w, const float* norm_b,
    const float* head_w, float head_b
) {
    return create_engine_impl<float>(
        width, tile_w, player_w, global_w, tidx, pidx, gidx,
        mean, sd, embed, tile_wt, tile_b, player_wt, player_b, glob_wt, glob_b,
        ln1_w, ln1_b, qkv_wt, qkv_b, out_wt, out_b,
        ln2_w, ln2_b, f1_wt, f1_b, f2_wt, f2_b,
        norm_w, norm_b, head_w, head_b);
}

void* v3_engine_create_f64(
    int width, int tile_w, int player_w, int global_w,
    const int32_t* tidx, const int32_t* pidx, const int32_t* gidx,
    const double* mean, const double* sd, const double* embed,
    const double* tile_wt, const double* tile_b,
    const double* player_wt, const double* player_b,
    const double* glob_wt, const double* glob_b,
    const double* const* ln1_w, const double* const* ln1_b,
    const double* const* qkv_wt, const double* const* qkv_b,
    const double* const* out_wt, const double* const* out_b,
    const double* const* ln2_w, const double* const* ln2_b,
    const double* const* f1_wt, const double* const* f1_b,
    const double* const* f2_wt, const double* const* f2_b,
    const double* norm_w, const double* norm_b,
    const double* head_w, double head_b
) {
    return create_engine_impl<double>(
        width, tile_w, player_w, global_w, tidx, pidx, gidx,
        mean, sd, embed, tile_wt, tile_b, player_wt, player_b, glob_wt, glob_b,
        ln1_w, ln1_b, qkv_wt, qkv_b, out_wt, out_b,
        ln2_w, ln2_b, f1_wt, f1_b, f2_wt, f2_b,
        norm_w, norm_b, head_w, head_b);
}

void v3_engine_destroy_f32(void* handle) {
    delete static_cast<TilesV3Engine<float>*>(handle);
}

void v3_engine_destroy_f64(void* handle) {
    delete static_cast<TilesV3Engine<double>*>(handle);
}

void v3_engine_forward_f32(void* handle, const float* xin, int B,
                           int standardize, int use_static_cache, float* out) {
    if (!handle || B <= 0) return;
    static_cast<TilesV3Engine<float>*>(handle)->forward(xin, B, standardize, use_static_cache, out);
}

void v3_engine_forward_f64(void* handle, const double* xin, int B,
                           int standardize, int use_static_cache, double* out) {
    if (!handle || B <= 0) return;
    static_cast<TilesV3Engine<double>*>(handle)->forward(xin, B, standardize, use_static_cache, out);
}

void v3_engine_cache_stats_f32(void* handle, uint64_t* hits, uint64_t* misses) {
    auto* e = static_cast<TilesV3Engine<float>*>(handle);
    if (hits) *hits = e ? e->cache_hits : 0;
    if (misses) *misses = e ? e->cache_misses : 0;
}

void v3_engine_cache_stats_f64(void* handle, uint64_t* hits, uint64_t* misses) {
    auto* e = static_cast<TilesV3Engine<double>*>(handle);
    if (hits) *hits = e ? e->cache_hits : 0;
    if (misses) *misses = e ? e->cache_misses : 0;
}

void v3_engine_clear_cache_f32(void* handle) {
    auto* e = static_cast<TilesV3Engine<float>*>(handle);
    if (!e) return;
    for (int c = 0; c < BOARD_CACHE_SLOTS; ++c) e->board_cache[c].valid = false;
    e->cache_hits = e->cache_misses = 0;
}

void v3_engine_clear_cache_f64(void* handle) {
    auto* e = static_cast<TilesV3Engine<double>*>(handle);
    if (!e) return;
    for (int c = 0; c < BOARD_CACHE_SLOTS; ++c) e->board_cache[c].valid = false;
    e->cache_hits = e->cache_misses = 0;
}

}  // extern "C"
