// C++17 / Apple Accelerate encoder-v3 observation extension and float64
// TilesValueNetV3 inference engine.
//
// Features:
//  1. 64-bit bitmask BFS extend_v3 (f64->f64, f64->f32, f32->f32) with exact
//     board-hit memcpy of the 396 graph columns and exact scalar belief math.
//  2. Fused float64 TilesV3Engine with:
//     - 8-entry LRU static-tile online-softmax Layer-0 board cache (exact
//       memcmp key verification, zero false hits), eliminating tile gather,
//       standardize, tile_proj, Layer-0 tile LN1/QKV, and 19x19 tile-tile
//       QK^T/softmax/AV on constant-board batches;
//     - per-tile input deduplication before projection & Layer-0 QKV on
//       mixed-board batches;
//     - Layer-3 last-token-only Q, attention, out_proj, LN2, FFN1, FFN2;
//     - L2-friendly B<=32 chunking;
//     - Apple Accelerate cblas_dgemm + vvexp on macOS with portable C++17 fallback.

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
constexpr int CHUNK_B = 32;
constexpr int BOARD_CACHE_SLOTS = 8;

constexpr double DECK[5] = {5.0, 14.0, 2.0, 2.0, 2.0};
constexpr double LN_EPS_F64 = 1e-5;

// ---------------------------------------------------------------------------
// Portable + Accelerate float64 BLAS / exp primitives
// ---------------------------------------------------------------------------

inline void gemm_f64(int trans_b, int M, int N, int K, double alpha,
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

inline void vexp_f64(double* x, int n) {
#if V3_HAS_ACCELERATE
    vvexp(x, x, &n);
#else
    for (int i = 0; i < n; ++i) x[i] = std::exp(x[i]);
#endif
}

inline void ln_f64(const double* __restrict x, const double* __restrict w,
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

inline void add_bias_f64(double* __restrict x, const double* __restrict b, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        double* xr = x + static_cast<size_t>(r) * cols;
        for (int j = 0; j < cols; ++j) xr[j] += b[j];
    }
}

inline void bias_relu_f64(double* __restrict x, const double* __restrict b, int rows, int cols) {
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
// TilesV3EngineF64
// ---------------------------------------------------------------------------

struct Span {
    int start;
    int len;
};

struct LayerF64 {
    double ln1_w[D_MODEL], ln1_b[D_MODEL];
    double qkv_wt[D_MODEL * 3 * D_MODEL], qkv_b[3 * D_MODEL];
    double out_wt[D_MODEL * D_MODEL], out_b[D_MODEL];
    double ln2_w[D_MODEL], ln2_b[D_MODEL];
    double f1_wt[D_MODEL * FFN_W], f1_b[FFN_W];
    double f2_wt[FFN_W * D_MODEL], f2_b[D_MODEL];
};

struct BoardCacheEntryF64 {
    bool valid = false;
    uint64_t hash = 0;
    uint64_t lru_tick = 0;
    int standardize = 1;
    std::vector<double> key_vals;
    double h0_tiles[N_TILES * D_MODEL];
    double qkv0_tiles[N_TILES * 3 * D_MODEL];
    double m_tt[HEADS * N_TILES];
    double Z_tt[HEADS * N_TILES];
    double C_tt[HEADS * N_TILES * HD];
};

struct TilesV3EngineF64 {
    int width = 0, tile_w = 0, player_w = 0, global_w = 0;
    std::vector<int32_t> tidx, pidx, gidx;
    std::vector<Span> tile_spans;
    int tile_span_total = 0;

    std::vector<double> mean, sd;
    double embed[T_TOKENS * D_MODEL];
    std::vector<double> tile_wt, player_wt, glob_wt;
    double tile_b[D_MODEL], player_b[D_MODEL], glob_b[D_MODEL];
    LayerF64 layers[LAYERS];
    double norm_w[D_MODEL], norm_b[D_MODEL], head_w[D_MODEL], head_b = 0.0;

    BoardCacheEntryF64 board_cache[BOARD_CACHE_SLOTS];
    uint64_t cache_tick = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;

    std::vector<double> x_std, tile_in, player_in, glob_in;
    std::vector<double> tile_proj, player_proj, glob_proj;
    std::vector<double> h, hn, qkv, qkv_compact, scores, attn_out, ffn;
    std::vector<double> exp_buf1, exp_buf2, dyn_probs;
    std::vector<double> tile_key_tmp;

    void init_spans_and_ws() {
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

    bool chunk_same_board(const double* xin, int B) const {
        if (B <= 1) return true;
        const double* row0 = xin;
        for (int b = 1; b < B; ++b) {
            const double* rowb = xin + static_cast<size_t>(b) * width;
            for (const Span& sp : tile_spans) {
                if (std::memcmp(row0 + sp.start, rowb + sp.start,
                                static_cast<size_t>(sp.len) * sizeof(double)) != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    const BoardCacheEntryF64* lookup_or_build_board(const double* row0, int standardize) {
        double* dst = tile_key_tmp.data();
        for (const Span& sp : tile_spans) {
            std::memcpy(dst, row0 + sp.start, static_cast<size_t>(sp.len) * sizeof(double));
            dst += sp.len;
        }
        const size_t key_bytes = static_cast<size_t>(tile_span_total) * sizeof(double);
        uint64_t hval = fnv1a_bytes(tile_key_tmp.data(), key_bytes);
        ++cache_tick;

        int victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (int c = 0; c < BOARD_CACHE_SLOTS; ++c) {
            BoardCacheEntryF64& entry = board_cache[c];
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
        BoardCacheEntryF64& slot = board_cache[victim];
        slot.valid = true;
        slot.hash = hval;
        slot.lru_tick = cache_tick;
        slot.standardize = standardize;
        std::memcpy(slot.key_vals.data(), tile_key_tmp.data(), key_bytes);

        double* tin = tile_in.data();
        const int n_ti = N_TILES * tile_w;
        if (standardize) {
            for (int k = 0; k < n_ti; ++k) {
                int idx = tidx[static_cast<size_t>(k)];
                tin[k] = (row0[idx] - mean[static_cast<size_t>(idx)]) / sd[static_cast<size_t>(idx)];
            }
        } else {
            for (int k = 0; k < n_ti; ++k) tin[k] = row0[tidx[static_cast<size_t>(k)]];
        }

        gemm_f64(0, N_TILES, D_MODEL, tile_w, 1.0,
                 tin, tile_w, tile_wt.data(), D_MODEL, 0.0,
                 slot.h0_tiles, D_MODEL);
        add_bias_f64(slot.h0_tiles, tile_b, N_TILES, D_MODEL);
        for (int j = 0; j < N_TILES * D_MODEL; ++j) slot.h0_tiles[j] += embed[j];

        const LayerF64& ly0 = layers[0];
        double hn_tiles[N_TILES * D_MODEL];
        ln_f64(slot.h0_tiles, ly0.ln1_w, ly0.ln1_b, hn_tiles, N_TILES);
        gemm_f64(0, N_TILES, 3 * D_MODEL, D_MODEL, 1.0,
                 hn_tiles, D_MODEL, ly0.qkv_wt, 3 * D_MODEL, 0.0,
                 slot.qkv0_tiles, 3 * D_MODEL);
        add_bias_f64(slot.qkv0_tiles, ly0.qkv_b, N_TILES, 3 * D_MODEL);

        const double inv_s = 1.0 / std::sqrt(static_cast<double>(HD));
        double S[N_TILES * N_TILES];
        for (int hd = 0; hd < HEADS; ++hd) {
            gemm_f64(1, N_TILES, N_TILES, HD, inv_s,
                     slot.qkv0_tiles + hd * HD, 3 * D_MODEL,
                     slot.qkv0_tiles + D_MODEL + hd * HD, 3 * D_MODEL,
                     0.0, S, N_TILES);
            for (int i = 0; i < N_TILES; ++i) {
                double* si = S + i * N_TILES;
                double mx = si[0];
                for (int j = 1; j < N_TILES; ++j) if (si[j] > mx) mx = si[j];
                slot.m_tt[hd * N_TILES + i] = mx;
                for (int j = 0; j < N_TILES; ++j) si[j] -= mx;
            }
            vexp_f64(S, N_TILES * N_TILES);
            for (int i = 0; i < N_TILES; ++i) {
                const double* si = S + i * N_TILES;
                double sum = 0.0;
                for (int j = 0; j < N_TILES; ++j) sum += si[j];
                slot.Z_tt[hd * N_TILES + i] = sum;
            }
            gemm_f64(0, N_TILES, HD, N_TILES, 1.0,
                     S, N_TILES,
                     slot.qkv0_tiles + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                     0.0, slot.C_tt + hd * N_TILES * HD, HD);
        }
        return &slot;
    }

    void run_layers_1_to_head(int B, double* out) {
        const int N = B * T_TOKENS;
        const double inv_s = 1.0 / std::sqrt(static_cast<double>(HD));
        const int tot_sc = B * HEADS * T_TOKENS * T_TOKENS;

        for (int l = 1; l < LAYERS - 1; ++l) {
            const LayerF64& ly = layers[l];
            ln_f64(h.data(), ly.ln1_w, ly.ln1_b, hn.data(), N);
            gemm_f64(0, N, 3 * D_MODEL, D_MODEL, 1.0,
                     hn.data(), D_MODEL, ly.qkv_wt, 3 * D_MODEL, 0.0,
                     qkv.data(), 3 * D_MODEL);
            add_bias_f64(qkv.data(), ly.qkv_b, N, 3 * D_MODEL);

            for (int b = 0; b < B; ++b) {
                const double* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    gemm_f64(1, T_TOKENS, T_TOKENS, HD, inv_s,
                             base + hd * HD, 3 * D_MODEL,
                             base + D_MODEL + hd * HD, 3 * D_MODEL,
                             0.0,
                             scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                             T_TOKENS);
                }
            }
            for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
                double* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
                double mx = sr[0];
                for (int j = 1; j < T_TOKENS; ++j) if (sr[j] > mx) mx = sr[j];
                for (int j = 0; j < T_TOKENS; ++j) sr[j] -= mx;
            }
            vexp_f64(scores.data(), tot_sc);
            for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
                double* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
                double s = 0.0;
                for (int j = 0; j < T_TOKENS; ++j) s += sr[j];
                double inv = 1.0 / s;
                for (int j = 0; j < T_TOKENS; ++j) sr[j] *= inv;
            }
            for (int b = 0; b < B; ++b) {
                const double* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
                double* ob = attn_out.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    gemm_f64(0, T_TOKENS, HD, T_TOKENS, 1.0,
                             scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                             T_TOKENS,
                             base + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                             0.0, ob + hd * HD, D_MODEL);
                }
            }
            add_bias_f64(h.data(), ly.out_b, N, D_MODEL);
            gemm_f64(0, N, D_MODEL, D_MODEL, 1.0,
                     attn_out.data(), D_MODEL, ly.out_wt, D_MODEL, 1.0,
                     h.data(), D_MODEL);

            ln_f64(h.data(), ly.ln2_w, ly.ln2_b, hn.data(), N);
            gemm_f64(0, N, FFN_W, D_MODEL, 1.0,
                     hn.data(), D_MODEL, ly.f1_wt, FFN_W, 0.0,
                     ffn.data(), FFN_W);
            bias_relu_f64(ffn.data(), ly.f1_b, N, FFN_W);
            add_bias_f64(h.data(), ly.f2_b, N, D_MODEL);
            gemm_f64(0, N, D_MODEL, FFN_W, 1.0,
                     ffn.data(), FFN_W, ly.f2_wt, D_MODEL, 1.0,
                     h.data(), D_MODEL);
        }

        // Layer 3: global token (index 23) only.
        {
            const LayerF64& ly = layers[LAYERS - 1];
            ln_f64(h.data(), ly.ln1_w, ly.ln1_b, hn.data(), N);
            gemm_f64(0, N, 2 * D_MODEL, D_MODEL, 1.0,
                     hn.data(), D_MODEL, ly.qkv_wt + D_MODEL, 3 * D_MODEL,
                     0.0, qkv.data(), 2 * D_MODEL);
            add_bias_f64(qkv.data(), ly.qkv_b + D_MODEL, N, 2 * D_MODEL);

            double* g_hn = attn_out.data();
            double* g_q = ffn.data();
            for (int b = 0; b < B; ++b) {
                std::memcpy(g_hn + static_cast<size_t>(b) * D_MODEL,
                            hn.data() + (static_cast<size_t>(b) * T_TOKENS + (T_TOKENS - 1)) * D_MODEL,
                            D_MODEL * sizeof(double));
            }
            gemm_f64(0, B, D_MODEL, D_MODEL, 1.0,
                     g_hn, D_MODEL, ly.qkv_wt, 3 * D_MODEL,
                     0.0, g_q, D_MODEL);
            add_bias_f64(g_q, ly.qkv_b, B, D_MODEL);

            const int tot3 = B * HEADS * T_TOKENS;
            for (int b = 0; b < B; ++b) {
                const double* kv = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 2 * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    const double* q = g_q + static_cast<size_t>(b) * D_MODEL + hd * HD;
                    double* sc = scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS;
                    for (int t = 0; t < T_TOKENS; ++t) {
                        const double* kt = kv + static_cast<size_t>(t) * 2 * D_MODEL + hd * HD;
                        double dot = 0.0;
                        for (int j = 0; j < HD; ++j) dot += q[j] * kt[j];
                        sc[t] = dot * inv_s;
                    }
                    double mx = sc[0];
                    for (int t = 1; t < T_TOKENS; ++t) if (sc[t] > mx) mx = sc[t];
                    for (int t = 0; t < T_TOKENS; ++t) sc[t] -= mx;
                }
            }
            vexp_f64(scores.data(), tot3);

            double* g_aout = hn.data();
            for (int b = 0; b < B; ++b) {
                const double* kv = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 2 * D_MODEL;
                for (int hd = 0; hd < HEADS; ++hd) {
                    const double* sc = scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS;
                    double sum = 0.0;
                    for (int t = 0; t < T_TOKENS; ++t) sum += sc[t];
                    double inv = 1.0 / sum;
                    double* dst = g_aout + static_cast<size_t>(b) * D_MODEL + hd * HD;
                    std::memset(dst, 0, HD * sizeof(double));
                    for (int t = 0; t < T_TOKENS; ++t) {
                        double w = sc[t] * inv;
                        const double* vt = kv + static_cast<size_t>(t) * 2 * D_MODEL + D_MODEL + hd * HD;
                        for (int j = 0; j < HD; ++j) dst[j] += w * vt[j];
                    }
                }
            }

            double* g_h = attn_out.data();
            for (int b = 0; b < B; ++b) {
                std::memcpy(g_h + static_cast<size_t>(b) * D_MODEL,
                            h.data() + (static_cast<size_t>(b) * T_TOKENS + (T_TOKENS - 1)) * D_MODEL,
                            D_MODEL * sizeof(double));
            }
            add_bias_f64(g_h, ly.out_b, B, D_MODEL);
            gemm_f64(0, B, D_MODEL, D_MODEL, 1.0,
                     g_aout, D_MODEL, ly.out_wt, D_MODEL, 1.0,
                     g_h, D_MODEL);
            ln_f64(g_h, ly.ln2_w, ly.ln2_b, g_aout, B);
            gemm_f64(0, B, FFN_W, D_MODEL, 1.0,
                     g_aout, D_MODEL, ly.f1_wt, FFN_W, 0.0,
                     ffn.data(), FFN_W);
            bias_relu_f64(ffn.data(), ly.f1_b, B, FFN_W);
            add_bias_f64(g_h, ly.f2_b, B, D_MODEL);
            gemm_f64(0, B, D_MODEL, FFN_W, 1.0,
                     ffn.data(), FFN_W, ly.f2_wt, D_MODEL, 1.0,
                     g_h, D_MODEL);

            ln_f64(g_h, norm_w, norm_b, g_aout, B);
            for (int b = 0; b < B; ++b) {
                const double* nr = g_aout + static_cast<size_t>(b) * D_MODEL;
                double acc = head_b;
                for (int j = 0; j < D_MODEL; ++j) acc += nr[j] * head_w[j];
                out[b] = acc;
            }
        }
    }

    void run_chunk_static_board(const double* xin, int B, int standardize, double* out) {
        const BoardCacheEntryF64* bc = lookup_or_build_board(xin, standardize);
        const int N = B * T_TOKENS;
        const double inv_s = 1.0 / std::sqrt(static_cast<double>(HD));

        const int np = N_PLAYERS * player_w;
        for (int b = 0; b < B; ++b) {
            const double* xr = xin + static_cast<size_t>(b) * width;
            double* pi = player_in.data() + static_cast<size_t>(b) * np;
            double* gi = glob_in.data() + static_cast<size_t>(b) * global_w;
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

        gemm_f64(0, B * N_PLAYERS, D_MODEL, player_w, 1.0,
                 player_in.data(), player_w, player_wt.data(), D_MODEL,
                 0.0, player_proj.data(), D_MODEL);
        add_bias_f64(player_proj.data(), player_b, B * N_PLAYERS, D_MODEL);
        gemm_f64(0, B, D_MODEL, global_w, 1.0,
                 glob_in.data(), global_w, glob_wt.data(), D_MODEL,
                 0.0, glob_proj.data(), D_MODEL);
        add_bias_f64(glob_proj.data(), glob_b, B, D_MODEL);

        double* h_dyn = attn_out.data();
        const double* emb_dyn = embed + N_TILES * D_MODEL;
        for (int b = 0; b < B; ++b) {
            double* hb = h.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            std::memcpy(hb, bc->h0_tiles, N_TILES * D_MODEL * sizeof(double));
            double* hdyn_dst = hb + N_TILES * D_MODEL;
            std::memcpy(hdyn_dst, player_proj.data() + static_cast<size_t>(b) * N_PLAYERS * D_MODEL,
                        N_PLAYERS * D_MODEL * sizeof(double));
            std::memcpy(hdyn_dst + N_PLAYERS * D_MODEL, glob_proj.data() + static_cast<size_t>(b) * D_MODEL,
                        D_MODEL * sizeof(double));
            double* pack_dst = h_dyn + static_cast<size_t>(b) * N_DYN * D_MODEL;
            for (int j = 0; j < N_DYN * D_MODEL; ++j) {
                double v = hdyn_dst[j] + emb_dyn[j];
                hdyn_dst[j] = v;
                pack_dst[j] = v;
            }
        }

        const LayerF64& ly0 = layers[0];
        ln_f64(h_dyn, ly0.ln1_w, ly0.ln1_b, hn.data(), B * N_DYN);
        double* qkv_dyn = qkv.data();
        gemm_f64(0, B * N_DYN, 3 * D_MODEL, D_MODEL, 1.0,
                 hn.data(), D_MODEL, ly0.qkv_wt, 3 * D_MODEL,
                 0.0, qkv_dyn, 3 * D_MODEL);
        add_bias_f64(qkv_dyn, ly0.qkv_b, B * N_DYN, 3 * D_MODEL);

        const size_t cross_stride = static_cast<size_t>(B) * N_DYN * N_TILES;
        double* S_tp = scores.data();
        double* S_pt = S_tp + static_cast<size_t>(HEADS) * cross_stride;
        for (int hd = 0; hd < HEADS; ++hd) {
            gemm_f64(1, B * N_DYN, N_TILES, HD, inv_s,
                     qkv_dyn + D_MODEL + hd * HD, 3 * D_MODEL,
                     bc->qkv0_tiles + hd * HD, 3 * D_MODEL,
                     0.0, S_tp + static_cast<size_t>(hd) * cross_stride, N_TILES);
            gemm_f64(1, B * N_DYN, N_TILES, HD, inv_s,
                     qkv_dyn + hd * HD, 3 * D_MODEL,
                     bc->qkv0_tiles + D_MODEL + hd * HD, 3 * D_MODEL,
                     0.0, S_pt + static_cast<size_t>(hd) * cross_stride, N_TILES);
        }

        for (int b = 0; b < B; ++b) {
            const double* qd_b = qkv_dyn + static_cast<size_t>(b) * N_DYN * 3 * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                const double* stp_b = S_tp + (static_cast<size_t>(hd) * B + b) * N_DYN * N_TILES;
                const double* spt_b = S_pt + (static_cast<size_t>(hd) * B + b) * N_DYN * N_TILES;
                const double* m_tt = bc->m_tt + hd * N_TILES;
                double* e1 = exp_buf1.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES * N_DYN;
                double* e2 = exp_buf2.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES;
                for (int i = 0; i < N_TILES; ++i) {
                    double s0 = stp_b[0 * N_TILES + i];
                    double s1 = stp_b[1 * N_TILES + i];
                    double s2 = stp_b[2 * N_TILES + i];
                    double s3 = stp_b[3 * N_TILES + i];
                    double s4 = stp_b[4 * N_TILES + i];
                    double m = m_tt[i];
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

                double* dp_h = dyn_probs.data() + (static_cast<size_t>(hd) * B + b) * N_DYN * T_TOKENS;
                for (int i = 0; i < N_DYN; ++i) {
                    double* row = dp_h + i * T_TOKENS;
                    std::memcpy(row, spt_b + i * N_TILES, N_TILES * sizeof(double));
                    const double* qi = qd_b + i * 3 * D_MODEL + hd * HD;
                    for (int j = 0; j < N_DYN; ++j) {
                        const double* kj = qd_b + j * 3 * D_MODEL + D_MODEL + hd * HD;
                        double dot = 0.0;
                        for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                        row[N_TILES + j] = dot * inv_s;
                    }
                    double mx = row[0];
                    for (int j = 1; j < T_TOKENS; ++j) if (row[j] > mx) mx = row[j];
                    for (int j = 0; j < T_TOKENS; ++j) row[j] -= mx;
                }
            }
        }

        vexp_f64(exp_buf1.data(), B * HEADS * N_TILES * N_DYN);
        vexp_f64(exp_buf2.data(), B * HEADS * N_TILES);
        vexp_f64(dyn_probs.data(), B * HEADS * N_DYN * T_TOKENS);

        for (int r = 0; r < B * HEADS * N_DYN; ++r) {
            double* row = dyn_probs.data() + static_cast<size_t>(r) * T_TOKENS;
            double sum = 0.0;
            for (int j = 0; j < T_TOKENS; ++j) sum += row[j];
            double inv = 1.0 / sum;
            for (int j = 0; j < T_TOKENS; ++j) row[j] *= inv;
        }

        double* dyn_tile_av = ffn.data();
        for (int hd = 0; hd < HEADS; ++hd) {
            gemm_f64(0, B * N_DYN, HD, N_TILES, 1.0,
                     dyn_probs.data() + static_cast<size_t>(hd) * B * N_DYN * T_TOKENS, T_TOKENS,
                     bc->qkv0_tiles + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                     0.0,
                     dyn_tile_av + static_cast<size_t>(hd) * B * N_DYN * HD, HD);
        }

        for (int b = 0; b < B; ++b) {
            const double* qd_b = qkv_dyn + static_cast<size_t>(b) * N_DYN * 3 * D_MODEL;
            double* ob = attn_out.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                const double* Z_tt = bc->Z_tt + hd * N_TILES;
                const double* C_tt = bc->C_tt + hd * N_TILES * HD;
                const double* e1 = exp_buf1.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES * N_DYN;
                const double* e2 = exp_buf2.data() + (static_cast<size_t>(b) * HEADS + hd) * N_TILES;
                const double* v0 = qd_b + 0 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const double* v1 = qd_b + 1 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const double* v2 = qd_b + 2 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const double* v3 = qd_b + 3 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;
                const double* v4 = qd_b + 4 * 3 * D_MODEL + 2 * D_MODEL + hd * HD;

                for (int i = 0; i < N_TILES; ++i) {
                    double a = e2[i];
                    double w0 = e1[i * 5 + 0], w1 = e1[i * 5 + 1], w2 = e1[i * 5 + 2],
                           w3 = e1[i * 5 + 3], w4 = e1[i * 5 + 4];
                    double invZ = 1.0 / (a * Z_tt[i] + w0 + w1 + w2 + w3 + w4);
                    double ca = a * invZ, cw0 = w0 * invZ, cw1 = w1 * invZ,
                           cw2 = w2 * invZ, cw3 = w3 * invZ, cw4 = w4 * invZ;
                    const double* ct = C_tt + i * HD;
                    double* dst = ob + i * D_MODEL + hd * HD;
                    for (int j = 0; j < HD; ++j) {
                        dst[j] = ca * ct[j] + cw0 * v0[j] + cw1 * v1[j] +
                                 cw2 * v2[j] + cw3 * v3[j] + cw4 * v4[j];
                    }
                }

                const double* dp_h = dyn_probs.data() + (static_cast<size_t>(hd) * B + b) * N_DYN * T_TOKENS;
                const double* dt_av = dyn_tile_av + (static_cast<size_t>(hd) * B + b) * N_DYN * HD;
                for (int i = 0; i < N_DYN; ++i) {
                    const double* w = dp_h + i * T_TOKENS + N_TILES;
                    const double* base_av = dt_av + i * HD;
                    double* dst = ob + (N_TILES + i) * D_MODEL + hd * HD;
                    double w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
                    for (int j = 0; j < HD; ++j) {
                        dst[j] = base_av[j] + w0 * v0[j] + w1 * v1[j] +
                                 w2 * v2[j] + w3 * v3[j] + w4 * v4[j];
                    }
                }
            }
        }

        add_bias_f64(h.data(), ly0.out_b, N, D_MODEL);
        gemm_f64(0, N, D_MODEL, D_MODEL, 1.0,
                 attn_out.data(), D_MODEL, ly0.out_wt, D_MODEL, 1.0,
                 h.data(), D_MODEL);
        ln_f64(h.data(), ly0.ln2_w, ly0.ln2_b, hn.data(), N);
        gemm_f64(0, N, FFN_W, D_MODEL, 1.0,
                 hn.data(), D_MODEL, ly0.f1_wt, FFN_W, 0.0,
                 ffn.data(), FFN_W);
        bias_relu_f64(ffn.data(), ly0.f1_b, N, FFN_W);
        add_bias_f64(h.data(), ly0.f2_b, N, D_MODEL);
        gemm_f64(0, N, D_MODEL, FFN_W, 1.0,
                 ffn.data(), FFN_W, ly0.f2_wt, D_MODEL, 1.0,
                 h.data(), D_MODEL);

        run_layers_1_to_head(B, out);
    }

    void run_chunk_mixed_board(const double* xin, int B, int standardize, double* out) {
        const int N = B * T_TOKENS;
        const double* xuse = xin;
        if (standardize) {
            for (int b = 0; b < B; ++b) {
                const double* xr = xin + static_cast<size_t>(b) * width;
                double* yr = x_std.data() + static_cast<size_t>(b) * width;
                for (int j = 0; j < width; ++j) {
                    yr[j] = (xr[j] - mean[static_cast<size_t>(j)]) / sd[static_cast<size_t>(j)];
                }
            }
            xuse = x_std.data();
        }

        int recent[N_TILES];
        int tile_map[CHUNK_B * N_TILES];
        int tile_pos_of[CHUNK_B * N_TILES];
        int uniq_tiles = 0;
        const size_t tile_bytes = static_cast<size_t>(tile_w) * sizeof(double);
        const int np = N_PLAYERS * player_w;

        for (int b = 0; b < B; ++b) {
            const double* xb = xuse + static_cast<size_t>(b) * width;
            for (int t = 0; t < N_TILES; ++t) {
                double* dst = tile_in.data() + static_cast<size_t>(uniq_tiles) * tile_w;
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
            double* pi = player_in.data() + static_cast<size_t>(b) * np;
            for (int k = 0; k < np; ++k) pi[k] = xb[pidx[static_cast<size_t>(k)]];
            double* gi = glob_in.data() + static_cast<size_t>(b) * global_w;
            for (int k = 0; k < global_w; ++k) gi[k] = xb[gidx[static_cast<size_t>(k)]];
        }

        gemm_f64(0, uniq_tiles, D_MODEL, tile_w, 1.0,
                 tile_in.data(), tile_w, tile_wt.data(), D_MODEL,
                 0.0, tile_proj.data(), D_MODEL);
        add_bias_f64(tile_proj.data(), tile_b, uniq_tiles, D_MODEL);
        for (int u = 0; u < uniq_tiles; ++u) {
            double* dst = tile_proj.data() + static_cast<size_t>(u) * D_MODEL;
            const double* emb = embed + static_cast<size_t>(tile_pos_of[u]) * D_MODEL;
            for (int j = 0; j < D_MODEL; ++j) dst[j] += emb[j];
        }

        gemm_f64(0, B * N_PLAYERS, D_MODEL, player_w, 1.0,
                 player_in.data(), player_w, player_wt.data(), D_MODEL,
                 0.0, player_proj.data(), D_MODEL);
        add_bias_f64(player_proj.data(), player_b, B * N_PLAYERS, D_MODEL);
        gemm_f64(0, B, D_MODEL, global_w, 1.0,
                 glob_in.data(), global_w, glob_wt.data(), D_MODEL,
                 0.0, glob_proj.data(), D_MODEL);
        add_bias_f64(glob_proj.data(), glob_b, B, D_MODEL);

        const int M_uniq = uniq_tiles + B * N_DYN;
        double* uniq_h = attn_out.data();
        std::memcpy(uniq_h, tile_proj.data(), static_cast<size_t>(uniq_tiles) * D_MODEL * sizeof(double));
        const double* emb_dyn = embed + N_TILES * D_MODEL;
        for (int b = 0; b < B; ++b) {
            double* hb = h.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            for (int t = 0; t < N_TILES; ++t) {
                std::memcpy(hb + static_cast<size_t>(t) * D_MODEL,
                            tile_proj.data() + static_cast<size_t>(tile_map[b * N_TILES + t]) * D_MODEL,
                            D_MODEL * sizeof(double));
            }
            double* hdyn = hb + N_TILES * D_MODEL;
            std::memcpy(hdyn, player_proj.data() + static_cast<size_t>(b) * N_PLAYERS * D_MODEL,
                        N_PLAYERS * D_MODEL * sizeof(double));
            std::memcpy(hdyn + N_PLAYERS * D_MODEL, glob_proj.data() + static_cast<size_t>(b) * D_MODEL,
                        D_MODEL * sizeof(double));
            double* pack_dst = uniq_h + static_cast<size_t>(uniq_tiles + b * N_DYN) * D_MODEL;
            for (int j = 0; j < N_DYN * D_MODEL; ++j) {
                double v = hdyn[j] + emb_dyn[j];
                hdyn[j] = v;
                pack_dst[j] = v;
            }
        }

        const LayerF64& ly0 = layers[0];
        ln_f64(uniq_h, ly0.ln1_w, ly0.ln1_b, hn.data(), M_uniq);
        double* qkv_c = qkv_compact.data();
        gemm_f64(0, M_uniq, 3 * D_MODEL, D_MODEL, 1.0,
                 hn.data(), D_MODEL, ly0.qkv_wt, 3 * D_MODEL,
                 0.0, qkv_c, 3 * D_MODEL);
        add_bias_f64(qkv_c, ly0.qkv_b, M_uniq, 3 * D_MODEL);

        for (int b = 0; b < B; ++b) {
            double* qb = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
            for (int t = 0; t < N_TILES; ++t) {
                std::memcpy(qb + static_cast<size_t>(t) * 3 * D_MODEL,
                            qkv_c + static_cast<size_t>(tile_map[b * N_TILES + t]) * 3 * D_MODEL,
                            3 * D_MODEL * sizeof(double));
            }
            std::memcpy(qb + static_cast<size_t>(N_TILES) * 3 * D_MODEL,
                        qkv_c + static_cast<size_t>(uniq_tiles + b * N_DYN) * 3 * D_MODEL,
                        static_cast<size_t>(N_DYN) * 3 * D_MODEL * sizeof(double));
        }

        const double inv_s = 1.0 / std::sqrt(static_cast<double>(HD));
        const int tot_sc = B * HEADS * T_TOKENS * T_TOKENS;
        for (int b = 0; b < B; ++b) {
            const double* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                gemm_f64(1, T_TOKENS, T_TOKENS, HD, inv_s,
                         base + hd * HD, 3 * D_MODEL,
                         base + D_MODEL + hd * HD, 3 * D_MODEL,
                         0.0,
                         scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                         T_TOKENS);
            }
        }
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            double* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
            double mx = sr[0];
            for (int j = 1; j < T_TOKENS; ++j) if (sr[j] > mx) mx = sr[j];
            for (int j = 0; j < T_TOKENS; ++j) sr[j] -= mx;
        }
        vexp_f64(scores.data(), tot_sc);
        for (int r = 0; r < B * HEADS * T_TOKENS; ++r) {
            double* sr = scores.data() + static_cast<size_t>(r) * T_TOKENS;
            double s = 0.0;
            for (int j = 0; j < T_TOKENS; ++j) s += sr[j];
            double inv = 1.0 / s;
            for (int j = 0; j < T_TOKENS; ++j) sr[j] *= inv;
        }
        for (int b = 0; b < B; ++b) {
            const double* base = qkv.data() + static_cast<size_t>(b) * T_TOKENS * 3 * D_MODEL;
            double* ob = attn_out.data() + static_cast<size_t>(b) * T_TOKENS * D_MODEL;
            for (int hd = 0; hd < HEADS; ++hd) {
                gemm_f64(0, T_TOKENS, HD, T_TOKENS, 1.0,
                         scores.data() + (static_cast<size_t>(b) * HEADS + hd) * T_TOKENS * T_TOKENS,
                         T_TOKENS,
                         base + 2 * D_MODEL + hd * HD, 3 * D_MODEL,
                         0.0, ob + hd * HD, D_MODEL);
            }
        }
        add_bias_f64(h.data(), ly0.out_b, N, D_MODEL);
        gemm_f64(0, N, D_MODEL, D_MODEL, 1.0,
                 attn_out.data(), D_MODEL, ly0.out_wt, D_MODEL, 1.0,
                 h.data(), D_MODEL);
        ln_f64(h.data(), ly0.ln2_w, ly0.ln2_b, hn.data(), N);
        gemm_f64(0, N, FFN_W, D_MODEL, 1.0,
                 hn.data(), D_MODEL, ly0.f1_wt, FFN_W, 0.0,
                 ffn.data(), FFN_W);
        bias_relu_f64(ffn.data(), ly0.f1_b, N, FFN_W);
        add_bias_f64(h.data(), ly0.f2_b, N, D_MODEL);
        gemm_f64(0, N, D_MODEL, FFN_W, 1.0,
                 ffn.data(), FFN_W, ly0.f2_wt, D_MODEL, 1.0,
                 h.data(), D_MODEL);

        run_layers_1_to_head(B, out);
    }

    void forward(const double* xin, int B, int standardize, int use_static_cache, double* out) {
        for (int s = 0; s < B; s += CHUNK_B) {
            int c = (B - s < CHUNK_B) ? (B - s) : CHUNK_B;
            const double* xchunk = xin + static_cast<size_t>(s) * width;
            if (use_static_cache && chunk_same_board(xchunk, c)) {
                run_chunk_static_board(xchunk, c, standardize, out + s);
            } else {
                run_chunk_mixed_board(xchunk, c, standardize, out + s);
            }
        }
    }
};

}  // namespace

extern "C" {

int v3_accel_has_accelerate() { return V3_HAS_ACCELERATE; }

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

// Stored end-turn rows have independent 19-byte contexts. Keep the regular
// scalar extension as the only implementation of belief and board features.
void v3_end_turn_rows(
    const double* x2, int n, const uint8_t* contexts,
    const int32_t* nbr, const int32_t* nbe, const int32_t* e_u, const int32_t* e_v,
    const uint64_t* v_adj, int actions_phase, double* out
) {
    const double zeros[5] = {};
    for (int i = 0; i < n; ++i, contexts += 19, x2 += V2_WIDTH, out += V3_WIDTH) {
        double cards[17];  // played[4,3], bought[5]
        std::copy_n(contexts, 17, cards);
        extend_v3_impl<double, double>(
            x2, 1, nbr, nbe, e_u, e_v, v_adj, cards,
            actions_phase, 0, 0, 0, -1, 1, contexts[17], contexts[18],
            0, zeros, 0.0, cards + 12, 0, 0, 0, zeros, zeros, out);
    }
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
    if (width <= 0 || tile_w <= 0 || player_w <= 0 || global_w <= 0) return nullptr;
    auto* e = new TilesV3EngineF64();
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
        LayerF64& ly = e->layers[l];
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

void v3_engine_destroy_f64(void* handle) {
    delete static_cast<TilesV3EngineF64*>(handle);
}

void v3_engine_forward_f64(void* handle, const double* xin, int B,
                           int standardize, int use_static_cache, double* out) {
    if (!handle || B <= 0) return;
    static_cast<TilesV3EngineF64*>(handle)->forward(xin, B, standardize, use_static_cache, out);
}

void v3_engine_cache_stats_f64(void* handle, uint64_t* hits, uint64_t* misses) {
    auto* e = static_cast<TilesV3EngineF64*>(handle);
    if (hits) *hits = e ? e->cache_hits : 0;
    if (misses) *misses = e ? e->cache_misses : 0;
}

void v3_engine_clear_cache_f64(void* handle) {
    auto* e = static_cast<TilesV3EngineF64*>(handle);
    if (!e) return;
    for (int c = 0; c < BOARD_CACHE_SLOTS; ++c) e->board_cache[c].valid = false;
    e->cache_hits = e->cache_misses = 0;
}

}  // extern "C"
