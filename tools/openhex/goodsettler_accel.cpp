// In-process FP32 GoodSettler board-transformer inference engine.
//
// Uses Apple Accelerate (AMX cblas_sgemm / cblas_sgemv) and ARM NEON on macOS
// Apple Silicon, with a portable C++17 fallback on non-Apple platforms. Weights
// are read directly from an mmap'd safetensors buffer (zero duplicate copies
// across arena worker processes). Supports B=1 and batched B>1 evaluation, exact
// 63-feature structural packing, and exact mask-gated head pruning.
//
// Third-party notices / attribution (full upstream NOTICE and licenses in
// repo root THIRD_PARTY_NOTICES):
//
// 1. Network forward pass and 63-feature structural packing port Good Settler
//    (commit 4242928e2deba104fbcba6a7f01c069d6bb9ec54):
//    Copyright 2026 Good Start Labs
//    Licensed under the Apache License, Version 2.0 (see THIRD_PARTY_NOTICES).
//
// 2. Fixed base-game board topology tables (HEX_TO_NODE, EDGE_TO_NODE,
//    PORT_TO_NODE) are derived from fastCatan (bundled in Good Settler):
//    Copyright (c) 2026 s1nbo
//    MIT License — Permission is hereby granted, free of charge, to any person
//    obtaining a copy of this software and associated documentation files (the
//    "Software"), to deal in the Software without restriction, including without
//    limitation the rights to use, copy, modify, merge, publish, distribute,
//    sublicense, and/or sell copies of the Software, and to permit persons to
//    whom the Software is furnished to do so, subject to the following
//    conditions: The above copyright notice and this permission notice shall be
//    included in all copies or substantial portions of the Software.
//    Full text in THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define GS_HAS_NEON 1
#else
#define GS_HAS_NEON 0
#endif

namespace {

constexpr int OBS_DIM = 1084;
constexpr int FEAT_DIM = 63;
constexpr int N_NODE = 54;
constexpr int N_EDGE = 72;
constexpr int N_HEX = 19;
constexpr int N_PORT = 9;
constexpr int N_SEAT = 4;
constexpr int N_TOK = N_NODE + N_HEX + N_SEAT + 1;  // 78
constexpr int D = 192;
constexpr int H = 6;
constexpr int DH = 32;
constexpr int FF = 768;
constexpr int N_LAYERS = 4;
constexpr int READ_W = 4 * D;  // 768
constexpr int GRU_H = 256;
constexpr int HEAD_IN = READ_W + GRU_H;  // 1024
constexpr int N_ACT = 286;

// Fixed base-game board topology (matches goodsettler.topology).
constexpr uint8_t HEX_TO_NODE[N_HEX][6] = {
    {0, 1, 2, 8, 9, 10},       {2, 3, 4, 10, 11, 12},     {4, 5, 6, 12, 13, 14},
    {7, 8, 9, 17, 18, 19},     {9, 10, 11, 19, 20, 21},   {11, 12, 13, 21, 22, 23},
    {13, 14, 15, 23, 24, 25},  {16, 17, 18, 27, 28, 29},  {18, 19, 20, 29, 30, 31},
    {20, 21, 22, 31, 32, 33},  {22, 23, 24, 33, 34, 35},  {24, 25, 26, 35, 36, 37},
    {28, 29, 30, 38, 39, 40},  {30, 31, 32, 40, 41, 42},  {32, 33, 34, 42, 43, 44},
    {34, 35, 36, 44, 45, 46},  {39, 40, 41, 47, 48, 49},  {41, 42, 43, 49, 50, 51},
    {43, 44, 45, 51, 52, 53},
};

constexpr uint8_t EDGE_TO_NODE[N_EDGE][2] = {
    {0, 1},   {1, 2},   {2, 3},   {3, 4},   {4, 5},   {5, 6},   {0, 8},   {2, 10},
    {4, 12},  {6, 14},  {7, 8},   {8, 9},   {9, 10},  {10, 11}, {11, 12}, {12, 13},
    {13, 14}, {14, 15}, {7, 17},  {9, 19},  {11, 21}, {13, 23}, {15, 25}, {16, 17},
    {17, 18}, {18, 19}, {19, 20}, {20, 21}, {21, 22}, {22, 23}, {23, 24}, {24, 25},
    {25, 26}, {16, 27}, {18, 29}, {20, 31}, {22, 33}, {24, 35}, {26, 37}, {27, 28},
    {28, 29}, {29, 30}, {30, 31}, {31, 32}, {32, 33}, {33, 34}, {34, 35}, {35, 36},
    {36, 37}, {28, 38}, {30, 40}, {32, 42}, {34, 44}, {36, 46}, {38, 39}, {39, 40},
    {40, 41}, {41, 42}, {42, 43}, {43, 44}, {44, 45}, {45, 46}, {39, 47}, {41, 49},
    {43, 51}, {45, 53}, {47, 48}, {48, 49}, {49, 50}, {50, 51}, {51, 52}, {52, 53},
};

constexpr uint8_t PORT_TO_NODE[N_PORT][2] = {
    {0, 1}, {3, 4}, {14, 15}, {26, 37}, {45, 46}, {50, 51}, {47, 48}, {28, 38}, {7, 17},
};

constexpr float PHI_DEV_TABLE[9] = {
    0.0f, 0.200f, 0.400f, 0.917f, 1.591f, 2.243f, 2.783f, 3.197f, 3.513f,
};
constexpr float BOARD_PIP_CAPS[5] = {15.0f, 20.0f, 20.0f, 20.0f, 15.0f};
constexpr float CURRENT_PIP_CAPS[5] = {90.0f, 120.0f, 120.0f, 120.0f, 90.0f};
constexpr float SEVEN_PRE_ROLL[4] = {
    0.0f,
    1.0f - (125.0f / 216.0f),
    1.0f - (25.0f / 36.0f),
    1.0f - (5.0f / 6.0f),
};
constexpr float SEVEN_POST_ROLL[4] = {
    1.0f - (125.0f / 216.0f),
    1.0f - (25.0f / 36.0f),
    1.0f - (5.0f / 6.0f),
    0.0f,
};

// -----------------------------------------------------------------------------
// BLAS / SIMD primitives
// -----------------------------------------------------------------------------

inline void gemm_nt(int M, int N, int K, float alpha,
                    const float* A, int lda, const float* B, int ldb,
                    float beta, float* C, int ldc) {
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K,
                alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int m = 0; m < M; ++m) {
        const float* am = A + m * lda;
        float* cm = C + m * ldc;
        for (int n = 0; n < N; ++n) {
            const float* bn = B + n * ldb;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += am[k] * bn[k];
            cm[n] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * cm[n]);
        }
    }
#endif
}

inline void gemm_nn(int M, int N, int K, float alpha,
                    const float* A, int lda, const float* B, int ldb,
                    float beta, float* C, int ldc) {
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int m = 0; m < M; ++m) {
        const float* am = A + m * lda;
        float* cm = C + m * ldc;
        if (beta == 0.0f) {
            for (int n = 0; n < N; ++n) cm[n] = 0.0f;
        } else if (beta != 1.0f) {
            for (int n = 0; n < N; ++n) cm[n] *= beta;
        }
        for (int k = 0; k < K; ++k) {
            float a = alpha * am[k];
            const float* bk = B + k * ldb;
            for (int n = 0; n < N; ++n) cm[n] += a * bk[n];
        }
    }
#endif
}

inline void gemv_n(int M, int K, float alpha,
                   const float* A, int lda, const float* x,
                   float beta, float* y) {
#ifdef __APPLE__
    cblas_sgemv(CblasRowMajor, CblasNoTrans, M, K, alpha, A, lda, x, 1, beta, y, 1);
#else
    for (int m = 0; m < M; ++m) {
        const float* am = A + m * lda;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += am[k] * x[k];
        y[m] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * y[m]);
    }
#endif
}

inline float dot_f32(const float* __restrict__ a, const float* __restrict__ b, int n) {
#if GS_HAS_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float res = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

#if GS_HAS_NEON
static inline float32x4_t neon_expf(float32x4_t x) {
    const float32x4_t v_max = vdupq_n_f32(88.3762626647949f);
    const float32x4_t v_min = vdupq_n_f32(-87.3365447505531f);
    x = vminq_f32(vmaxq_f32(x, v_min), v_max);
    const float32x4_t log2ef = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2ef));
    x = vfmsq_f32(x, fx, ln2_hi);
    x = vfmsq_f32(x, fx, ln2_lo);
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, x);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, x);
    y = vfmaq_f32(x, y, vmulq_f32(x, x));
    y = vaddq_f32(y, vdupq_n_f32(1.0f));
    int32x4_t emm0 = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23));
    return vmulq_f32(y, pow2n);
}
#endif

inline void layernorm_rows(const float* __restrict__ x, float* __restrict__ y,
                           const float* __restrict__ w, const float* __restrict__ b,
                           int rows, int cols) {
    const float inv_cols = 1.0f / float(cols);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + r * cols;
        float* yr = y + r * cols;
#if GS_HAS_NEON
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; c += 8) {
            s0 = vaddq_f32(s0, vld1q_f32(xr + c));
            s1 = vaddq_f32(s1, vld1q_f32(xr + c + 4));
        }
        float mean = vaddvq_f32(vaddq_f32(s0, s1)) * inv_cols;
        float32x4_t vmean = vdupq_n_f32(mean);
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; c += 8) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + c), vmean);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xr + c + 4), vmean);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
        }
        float inv_std = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(v0, v1)) * inv_cols + 1e-5f);
        float32x4_t vinv = vdupq_n_f32(inv_std);
        for (int c = 0; c < cols; c += 8) {
            float32x4_t n0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c), vmean), vinv);
            float32x4_t n1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c + 4), vmean), vinv);
            vst1q_f32(yr + c, vfmaq_f32(vld1q_f32(b + c), n0, vld1q_f32(w + c)));
            vst1q_f32(yr + c + 4, vfmaq_f32(vld1q_f32(b + c + 4), n1, vld1q_f32(w + c + 4)));
        }
#else
        float mean = 0.0f;
        for (int c = 0; c < cols; ++c) mean += xr[c];
        mean *= inv_cols;
        float var = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float d = xr[c] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / std::sqrt(var * inv_cols + 1e-5f);
        for (int c = 0; c < cols; ++c) yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
#endif
    }
}

inline void add_bias_rows(float* __restrict__ y, const float* __restrict__ b, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float* yr = y + r * cols;
        int c = 0;
#if GS_HAS_NEON
        for (; c + 4 <= cols; c += 4)
            vst1q_f32(yr + c, vaddq_f32(vld1q_f32(yr + c), vld1q_f32(b + c)));
#endif
        for (; c < cols; ++c) yr[c] += b[c];
    }
}

inline void add_residual_bias(float* __restrict__ t, const float* __restrict__ y,
                              const float* __restrict__ b, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float* tr = t + r * cols;
        const float* yr = y + r * cols;
        int c = 0;
#if GS_HAS_NEON
        for (; c + 4 <= cols; c += 4)
            vst1q_f32(tr + c, vaddq_f32(vld1q_f32(tr + c), vaddq_f32(vld1q_f32(yr + c), vld1q_f32(b + c))));
#endif
        for (; c < cols; ++c) tr[c] += yr[c] + b[c];
    }
}

inline void gelu_inplace(float* __restrict__ x, int n) {
#if GS_HAS_NEON
    const float32x4_t vinv_s2 = vdupq_n_f32(0.7071067811865475244f);
    const float32x4_t vmhalf = vdupq_n_f32(-0.5f);
    const float32x4_t vp = vdupq_n_f32(0.3275911f);
    const float32x4_t va1 = vdupq_n_f32(0.254829592f);
    const float32x4_t va2 = vdupq_n_f32(-0.284496736f);
    const float32x4_t va3 = vdupq_n_f32(1.421413741f);
    const float32x4_t va4 = vdupq_n_f32(-1.453152027f);
    const float32x4_t va5 = vdupq_n_f32(1.061405429f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const uint32x4_t vsignmask = vdupq_n_u32(0x80000000u);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vexp = neon_expf(vmulq_f32(vmhalf, vmulq_f32(vx, vx)));
        float32x4_t vz = vmulq_f32(vabsq_f32(vx), vinv_s2);
        float32x4_t denom = vfmaq_f32(vone, vp, vz);
        float32x4_t vt = vrecpeq_f32(denom);
        vt = vmulq_f32(vrecpsq_f32(denom, vt), vt);
        vt = vmulq_f32(vrecpsq_f32(denom, vt), vt);
        float32x4_t poly = vfmaq_f32(va4, va5, vt);
        poly = vfmaq_f32(va3, poly, vt);
        poly = vfmaq_f32(va2, poly, vt);
        poly = vfmaq_f32(va1, poly, vt);
        float32x4_t erf_abs = vsubq_f32(vone, vmulq_f32(vmulq_f32(poly, vt), vexp));
        uint32x4_t sign_bits = vandq_u32(vreinterpretq_u32_f32(vx), vsignmask);
        float32x4_t verf = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(erf_abs), sign_bits));
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(vhalf, vx), vaddq_f32(vone, verf)));
    }
    for (; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475244f));
    }
#else
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475244f));
    }
#endif
}

inline void softmax_78(float* __restrict__ mat) {
    for (int r = 0; r < N_TOK; ++r) {
        float* sr = mat + r * N_TOK;
#if GS_HAS_NEON
        float32x4_t vmax = vdupq_n_f32(-1e30f);
        for (int c = 0; c < 76; c += 4) vmax = vmaxq_f32(vmax, vld1q_f32(sr + c));
        float mx = std::max(vmaxvq_f32(vmax), std::max(sr[76], sr[77]));
        float32x4_t vmx = vdupq_n_f32(mx);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (int c = 0; c < 76; c += 4) {
            float32x4_t e = neon_expf(vsubq_f32(vld1q_f32(sr + c), vmx));
            vst1q_f32(sr + c, e);
            vsum = vaddq_f32(vsum, e);
        }
        float e76 = std::exp(sr[76] - mx);
        float e77 = std::exp(sr[77] - mx);
        sr[76] = e76;
        sr[77] = e77;
        float inv_sm = 1.0f / (vaddvq_f32(vsum) + e76 + e77);
        float32x4_t vinv = vdupq_n_f32(inv_sm);
        for (int c = 0; c < 76; c += 4) vst1q_f32(sr + c, vmulq_f32(vld1q_f32(sr + c), vinv));
        sr[76] *= inv_sm;
        sr[77] *= inv_sm;
#else
        float mx = sr[0];
        for (int c = 1; c < N_TOK; ++c) mx = std::max(mx, sr[c]);
        float sm = 0.0f;
        for (int c = 0; c < N_TOK; ++c) {
            sr[c] = std::exp(sr[c] - mx);
            sm += sr[c];
        }
        float inv_sm = 1.0f / sm;
        for (int c = 0; c < N_TOK; ++c) sr[c] *= inv_sm;
#endif
    }
}

// -----------------------------------------------------------------------------
// Topology precomputations & 63 structural features (exact match to features.py)
// -----------------------------------------------------------------------------

struct TopologyTables {
    uint8_t node_edges[N_NODE][3];  // N_EDGE sentinel for missing 3rd edge
    uint8_t node_adj[N_NODE][3];    // 255 sentinel
    uint8_t node_adj_cnt[N_NODE];
    uint8_t node_port[N_NODE];      // 255 sentinel if node has no port

    TopologyTables() {
        std::memset(node_edges, N_EDGE, sizeof(node_edges));
        std::memset(node_adj, 255, sizeof(node_adj));
        std::memset(node_adj_cnt, 0, sizeof(node_adj_cnt));
        std::memset(node_port, 255, sizeof(node_port));
        uint8_t fill[N_NODE] = {};
        for (int e = 0; e < N_EDGE; ++e) {
            uint8_t a = EDGE_TO_NODE[e][0], b = EDGE_TO_NODE[e][1];
            node_edges[a][fill[a]++] = uint8_t(e);
            node_edges[b][fill[b]++] = uint8_t(e);
            node_adj[a][node_adj_cnt[a]++] = b;
            node_adj[b][node_adj_cnt[b]++] = a;
        }
        for (int p = 0; p < N_PORT; ++p) {
            node_port[PORT_TO_NODE[p][0]] = uint8_t(p);
            node_port[PORT_TO_NODE[p][1]] = uint8_t(p);
        }
    }
};

static const TopologyTables TOPO;

inline float round_even_f32(float x) {
    // Matches torch.round / np.rint (round half to even).
    return std::nearbyintf(x);
}

inline void compute_distances(const float h[5], float& dist_city, float& dist_settle) {
    dist_city = (std::max(0.0f, 2.0f - h[3]) + std::max(0.0f, 3.0f - h[4])) / 5.0f;
    dist_settle = (std::max(0.0f, 1.0f - h[3]) + std::max(0.0f, 1.0f - h[2]) +
                   std::max(0.0f, 1.0f - h[0]) + std::max(0.0f, 1.0f - h[1])) / 4.0f;
}

void compute_features_one(const float* __restrict__ obs, float* __restrict__ out) {
    float hand[5], give[5], want[5], post_hand[5];
    for (int r = 0; r < 5; ++r) {
        hand[r] = round_even_f32(obs[64 + r] * 19.0f);
        give[r] = round_even_f32(obs[1062 + r] * 19.0f);
        want[r] = round_even_f32(obs[1067 + r] * 19.0f);
    }
    const float pending = (obs[1057] + obs[1058] + obs[1059] + obs[1060] > 0.5f) ? 1.0f : 0.0f;
    const float self_prop = (obs[1057] > 0.5f) ? 1.0f : 0.0f;
    const float sign = 1.0f - 2.0f * self_prop;
    bool all_payable = true;
    for (int r = 0; r < 5; ++r) {
        float inbound = sign * give[r];
        float outbound = sign * want[r];
        post_hand[r] = std::max(0.0f, hand[r] + inbound - outbound);
        float owed = std::max(0.0f, outbound);
        if (hand[r] - owed < 0.0f) all_payable = false;
    }
    const float payable = all_payable ? 1.0f : 0.0f;

    float d_city, d_settle, pd_city, pd_settle;
    compute_distances(hand, d_city, d_settle);
    compute_distances(post_hand, pd_city, pd_settle);
    const float syn = (2.0f - d_city - d_settle) * 0.5f;
    const float psyn = (2.0f - pd_city - pd_settle) * 0.5f;

    const float dev_count = obs[2] * 10.0f + obs[3] * 10.0f;
    int dev_idx = int(round_even_f32(dev_count));
    dev_idx = std::max(0, std::min(8, dev_idx));
    const float phi_dev = PHI_DEV_TABLE[dev_idx] / 3.0f;

    const float handsize = round_even_f32(obs[1] * 25.0f);
    const float discard_risk = std::max(0.0f, handsize - 7.0f) / 10.0f;

    // 0..10 scalars
    out[0] = syn;
    out[1] = d_city;
    out[2] = d_settle;
    out[3] = pending;
    out[4] = psyn * pending;
    out[5] = pd_city * pending;
    out[6] = pd_settle * pending;
    out[7] = (psyn - syn) * pending;
    out[8] = payable * pending;
    out[9] = phi_dev;
    out[10] = discard_risk;
    // 11..20 bundles
    for (int r = 0; r < 5; ++r) {
        out[11 + r] = give[r] / 3.0f;
        out[16 + r] = want[r] / 3.0f;
    }

    // Pip & port features
    float hex_pips[N_HEX];
    float board_total[5] = {};
    float node_res_pips[N_NODE][5] = {};
    for (int h = 0; h < N_HEX; ++h) {
        float num = round_even_f32(obs[914 + h] * 12.0f);
        float p = (num == 7.0f) ? 0.0f : std::max(0.0f, std::min(5.0f, 6.0f - std::fabs(7.0f - num)));
        hex_pips[h] = p;
        const float* hr = obs + 800 + h * 6;
        for (int r = 0; r < 5; ++r) {
            float hp = hr[r] * p;
            board_total[r] += hp;
            if (hp != 0.0f) {
                for (int k = 0; k < 6; ++k) node_res_pips[HEX_TO_NODE[h][k]][r] += hp;
            }
        }
    }

    bool occupied[N_NODE];
    float self_units[N_NODE];
    for (int n = 0; n < N_NODE; ++n) {
        const float* nd = obs + 80 + n * 8;
        float s = nd[0] + nd[1] + nd[2] + nd[3] + nd[4] + nd[5] + nd[6] + nd[7];
        occupied[n] = (s > 0.5f);
        self_units[n] = nd[0] + 2.0f * nd[1];
    }

    const bool setup = (obs[1006] + obs[1007]) > 0.5f;
    float remaining[5] = {};
    float current[5] = {};
    float ceiling[5] = {};
    bool own_port[6] = {};
    bool reach_port[6] = {};

    for (int n = 0; n < N_NODE; ++n) {
        bool adj_occ = false;
        for (int k = 0; k < TOPO.node_adj_cnt[n]; ++k) {
            if (occupied[TOPO.node_adj[n][k]]) {
                adj_occ = true;
                break;
            }
        }
        const bool is_legal = !occupied[n] && !adj_occ;
        bool is_reach = false;
        if (is_legal) {
            if (setup) {
                is_reach = true;
            } else {
                for (int k = 0; k < 3; ++k) {
                    uint8_t e = TOPO.node_edges[n][k];
                    if (e < N_EDGE && obs[512 + e * 4] > 0.5f) {
                        is_reach = true;
                        break;
                    }
                }
            }
        }
        const float su = self_units[n];
        for (int r = 0; r < 5; ++r) {
            float nrp = node_res_pips[n][r];
            if (is_legal && nrp > remaining[r]) remaining[r] = nrp;
            if (su != 0.0f) current[r] += nrp * su;
            if (is_reach && nrp > ceiling[r]) ceiling[r] = nrp;
        }
        uint8_t pt = TOPO.node_port[n];
        if (pt < N_PORT) {
            const float* pvec = obs + 933 + pt * 6;
            if (su > 0.5f) {
                for (int k = 0; k < 6; ++k)
                    if (pvec[k] > 0.5f) own_port[k] = true;
            }
            if (is_reach) {
                for (int k = 0; k < 6; ++k)
                    if (pvec[k] > 0.5f) reach_port[k] = true;
            }
        }
    }

    float max_hex_inc = 0.0f, tot_hex_inc = 0.0f;
    for (int h = 0; h < N_HEX; ++h) {
        float su_sum = 0.0f;
        for (int k = 0; k < 6; ++k) su_sum += self_units[HEX_TO_NODE[h][k]];
        float inc = hex_pips[h] * su_sum;
        tot_hex_inc += inc;
        if (inc > max_hex_inc) max_hex_inc = inc;
    }
    const float robber_attr = max_hex_inc / std::max(1.0f, tot_hex_inc);

    // 21..45 pip features
    for (int r = 0; r < 5; ++r) {
        float norm_ceil = ceiling[r] / 15.0f;
        float port_acc = (reach_port[r] || obs[8 + r] > 0.5f) ? 1.0f : 0.0f;
        out[21 + r] = board_total[r] / BOARD_PIP_CAPS[r];
        out[26 + r] = remaining[r] / 15.0f;
        out[31 + r] = current[r] / CURRENT_PIP_CAPS[r];
        out[36 + r] = norm_ceil;
        out[41 + r] = port_acc * norm_ceil;
    }

    // 46..50 seven-risk features
    const float hand_exp = std::max(0.0f, std::min(1.0f, (handsize - 4.0f) / 6.0f));
    float dice_sum = 0.0f;
    for (int k = 1019; k < 1031; ++k) dice_sum += obs[k];
    const float roll_res = (dice_sum > 0.5f) ? 1.0f : 0.0f;
    float cum_pre = 0.0f, cum_post = 0.0f;
    for (int s = 0; s < 4; ++s) {
        float cp = obs[15 + s * 16];
        cum_pre += cp * SEVEN_PRE_ROLL[s];
        cum_post += cp * SEVEN_POST_ROLL[s];
    }
    const float cum_seven = cum_pre * (1.0f - roll_res) + cum_post * roll_res;
    const float above7 = (handsize > 7.0f) ? 1.0f : 0.0f;
    const float at7 = (handsize == 7.0f) ? 1.0f : 0.0f;
    const float exp_before = cum_seven * (above7 + 0.5f * at7);
    const float disc_loss = (std::floor(handsize * 0.5f) / 10.0f) * above7;
    float opp_over7 = 0.0f;
    for (int s = 1; s < 4; ++s) {
        if (round_even_f32(obs[1 + s * 16] * 25.0f) > 7.0f) opp_over7 += 1.0f;
    }
    out[46] = hand_exp;
    out[47] = exp_before;
    out[48] = disc_loss;
    out[49] = robber_attr;
    out[50] = opp_over7 / 3.0f;

    // 51..62 port-status features
    const float own_3to1 = own_port[5] ? 1.0f : 0.0f;
    out[51] = own_3to1;
    bool reach_spec = false;
    for (int r = 0; r < 5; ++r) {
        float o2 = own_port[r] ? 1.0f : 0.0f;
        out[52 + r] = o2;
        out[57 + r] = o2 + 0.5f * own_3to1 * (1.0f - o2);
        if (reach_port[r]) reach_spec = true;
    }
    out[62] = (own_port[5] && reach_port[5] && !reach_spec) ? 1.0f : 0.0f;
}

// -----------------------------------------------------------------------------
// Model & scratch state
// -----------------------------------------------------------------------------

struct LayerW {
    const float* ln1_w;
    const float* ln1_b;
    const float* qkv_w;   // [576, 192]
    const float* qkv_b;   // [576]
    const float* proj_w;  // [192, 192]
    const float* proj_b;  // [192]
    const float* ln2_w;
    const float* ln2_b;
    const float* ff1_w;  // [768, 192]
    const float* ff1_b;  // [768]
    const float* ff2_w;  // [192, 768]
    const float* ff2_b;  // [192]
};

struct GsEngine {
    const float* in_node_w;  // [192, 26]
    const float* in_node_b;
    const float* in_hex_w;  // [192, 8]
    const float* in_hex_b;
    const float* in_seat_w;  // [192, 32]
    const float* in_seat_b;
    const float* in_glob_w;  // [192, 141]
    const float* in_glob_b;
    const float* pos;  // [78, 192]
    LayerW layers[N_LAYERS];
    const float* out_norm_w;
    const float* out_norm_b;
    const float* readout_w;  // [768, 768]
    const float* readout_b;
    const float* read_norm_w;
    const float* read_norm_b;
    const float* gru_w_ih;  // [768, 768]
    const float* gru_b_ih;
    const float* gru_w_hh;  // [768, 256]
    const float* gru_b_hh;
    const float* policy_w;  // [286, 1024]
    const float* policy_b;
    const float* q_settle_w;  // [192, 1024]
    const float* q_settle_b;
    const float* q_city_w;
    const float* q_city_b;
    const float* q_road_w;
    const float* q_road_b;
    const float* q_robber_w;
    const float* q_robber_b;

    // Precomputed once at model load.
    float rel_bias_mat[H * N_TOK * N_TOK];
    float logit_scale[4];

    // Reusable scratch buffers (resized lazily to max B seen).
    int cap_b = 0;
    std::vector<float> node_in;  // [B * 54 * 26]
    std::vector<float> hex_in;   // [B * 19 * 8]
    std::vector<float> seat_in;  // [B * 4 * 32]
    std::vector<float> glob_in;  // [B * 141]
    std::vector<float> t;        // [B * 78 * 192]
    std::vector<float> u;        // [B * 78 * 192]
    std::vector<float> qkv;      // [B * 78 * 576]
    std::vector<float> q_h;      // [78 * 32]
    std::vector<float> k_h;      // [78 * 32]
    std::vector<float> v_h;      // [78 * 32]
    std::vector<float> scores;   // [78 * 78]
    std::vector<float> attn_h;   // [78 * 32]
    std::vector<float> attn;     // [B * 78 * 192]
    std::vector<float> ff;       // [B * 78 * 768]
    std::vector<float> pooled;   // [B * 768]
    std::vector<float> z_pre;    // [B * 768]
    std::vector<float> z;        // [B * 768]
    std::vector<float> gi;       // [B * 768]
    std::vector<float> gh;       // [B * 768]
    std::vector<float> c;        // [B * 1024]
    std::vector<float> norm_tok; // [72 * 192]
    std::vector<float> edge_tok; // [72 * 192]

    void ensure_batch(int B) {
        if (B <= cap_b) return;
        cap_b = B;
        node_in.resize(size_t(B) * N_NODE * 26);
        hex_in.resize(size_t(B) * N_HEX * 8);
        seat_in.resize(size_t(B) * N_SEAT * 32);
        glob_in.resize(size_t(B) * 141);
        t.resize(size_t(B) * N_TOK * D);
        u.resize(size_t(B) * N_TOK * D);
        qkv.resize(size_t(B) * N_TOK * 3 * D);
        q_h.resize(N_TOK * DH);
        k_h.resize(N_TOK * DH);
        v_h.resize(N_TOK * DH);
        scores.resize(N_TOK * N_TOK);
        attn_h.resize(N_TOK * DH);
        attn.resize(size_t(B) * N_TOK * D);
        ff.resize(size_t(B) * N_TOK * FF);
        pooled.resize(size_t(B) * READ_W);
        z_pre.resize(size_t(B) * READ_W);
        z.resize(size_t(B) * READ_W);
        gi.resize(size_t(B) * READ_W);
        gh.resize(size_t(B) * READ_W);
        c.resize(size_t(B) * HEAD_IN);
        norm_tok.resize(N_EDGE * D);
        edge_tok.resize(N_EDGE * D);
    }

    void init_rel_bias(const float* rel_bias_50x6) {
        // Reconstruct relation table matching GoodSettlerNet.__init__ (edge_tokens=False).
        int types[N_TOK];
        for (int i = 0; i < N_NODE; ++i) types[i] = 0;
        for (int i = 0; i < N_HEX; ++i) types[N_NODE + i] = 2;
        for (int i = 0; i < N_SEAT; ++i) types[N_NODE + N_HEX + i] = 3;
        types[N_TOK - 1] = 4;

        bool adj[N_TOK][N_TOK] = {};
        for (int e = 0; e < N_EDGE; ++e) {
            int a = EDGE_TO_NODE[e][0], b = EDGE_TO_NODE[e][1];
            adj[a][b] = adj[b][a] = true;
        }
        const int o_hex = N_NODE;
        for (int h = 0; h < N_HEX; ++h) {
            for (int k = 0; k < 6; ++k) {
                int n = HEX_TO_NODE[h][k];
                adj[o_hex + h][n] = adj[n][o_hex + h] = true;
            }
            for (int h2 = 0; h2 < N_HEX; ++h2) {
                if (h2 == h) continue;
                bool shared = false;
                for (int k1 = 0; k1 < 6 && !shared; ++k1)
                    for (int k2 = 0; k2 < 6; ++k2)
                        if (HEX_TO_NODE[h][k1] == HEX_TO_NODE[h2][k2]) {
                            shared = true;
                            break;
                        }
                if (shared) adj[o_hex + h][o_hex + h2] = true;
            }
        }
        for (int i = 0; i < N_TOK; ++i) {
            for (int j = 0; j < N_TOK; ++j) {
                int r = (types[i] * 5 + types[j]) * 2 + (adj[i][j] ? 1 : 0);
                for (int h = 0; h < H; ++h) {
                    rel_bias_mat[(h * N_TOK + i) * N_TOK + j] = rel_bias_50x6[r * H + h];
                }
            }
        }
    }

    void build_tokens(int B, const float* obs_batch) {
        // Pack node[B*54, 26], hex[B*19, 8], seat[B*4, 32], glob[B, 141] from raw obs[B, 1084].
        for (int b = 0; b < B; ++b) {
            const float* o = obs_batch + size_t(b) * OBS_DIM;
            // Nodes: [nodes(8), node_port(6), inc_edges(12)]
            float* nb = node_in.data() + size_t(b) * N_NODE * 26;
            for (int n = 0; n < N_NODE; ++n) {
                float* dst = nb + n * 26;
                std::memcpy(dst, o + 80 + n * 8, 8 * sizeof(float));
                uint8_t pt = TOPO.node_port[n];
                if (pt < N_PORT) {
                    std::memcpy(dst + 8, o + 933 + pt * 6, 6 * sizeof(float));
                } else {
                    std::memset(dst + 8, 0, 6 * sizeof(float));
                }
                for (int k = 0; k < 3; ++k) {
                    uint8_t e = TOPO.node_edges[n][k];
                    if (e < N_EDGE) {
                        std::memcpy(dst + 14 + k * 4, o + 512 + e * 4, 4 * sizeof(float));
                    } else {
                        std::memset(dst + 14 + k * 4, 0, 4 * sizeof(float));
                    }
                }
            }
            // Hexes: [hexres(6), hexnum(1), robber(1)]
            float* hb = hex_in.data() + size_t(b) * N_HEX * 8;
            for (int h = 0; h < N_HEX; ++h) {
                float* dst = hb + h * 8;
                std::memcpy(dst, o + 800 + h * 6, 6 * sizeof(float));
                dst[6] = o[914 + h];
                dst[7] = o[987 + h];
            }
            // Seats: [seats(16), priv(16 for seat 0, 0 for seats 1..3)]
            float* sb = seat_in.data() + size_t(b) * N_SEAT * 32;
            for (int s = 0; s < N_SEAT; ++s) {
                float* dst = sb + s * 32;
                std::memcpy(dst, o + s * 16, 16 * sizeof(float));
                if (s == 0) {
                    std::memcpy(dst + 16, o + 64, 16 * sizeof(float));
                } else {
                    std::memset(dst + 16, 0, 16 * sizeof(float));
                }
            }
            // Global: [o[1006..1084] (78), structural_features (63)]
            float* gb = glob_in.data() + size_t(b) * 141;
            std::memcpy(gb, o + 1006, 78 * sizeof(float));
            compute_features_one(o, gb + 78);
        }

        // Project each token type straight into S.t[b, slice, 192] + add pos.
        // We project into temporary slices (or directly per-batch for B=1 to avoid scatter).
        if (B == 1) {
            float* tb = t.data();
            gemm_nt(N_NODE, D, 26, 1.0f, node_in.data(), 26, in_node_w, 26, 0.0f, tb, D);
            add_bias_rows(tb, in_node_b, N_NODE, D);
            gemm_nt(N_HEX, D, 8, 1.0f, hex_in.data(), 8, in_hex_w, 8, 0.0f, tb + N_NODE * D, D);
            add_bias_rows(tb + N_NODE * D, in_hex_b, N_HEX, D);
            gemm_nt(N_SEAT, D, 32, 1.0f, seat_in.data(), 32, in_seat_w, 32, 0.0f, tb + (N_NODE + N_HEX) * D, D);
            add_bias_rows(tb + (N_NODE + N_HEX) * D, in_seat_b, N_SEAT, D);
            gemv_n(D, 141, 1.0f, in_glob_w, 141, glob_in.data(), 0.0f, tb + (N_TOK - 1) * D);
            add_bias_rows(tb + (N_TOK - 1) * D, in_glob_b, 1, D);
            // Add pos[78, 192]
            for (int i = 0; i < N_TOK * D; ++i) tb[i] += pos[i];
        } else {
            // Batched projections into S.u, then scatter into S.t + pos.
            gemm_nt(B * N_NODE, D, 26, 1.0f, node_in.data(), 26, in_node_w, 26, 0.0f, u.data(), D);
            for (int b = 0; b < B; ++b) {
                float* dst = t.data() + size_t(b) * N_TOK * D;
                std::memcpy(dst, u.data() + size_t(b) * N_NODE * D, N_NODE * D * sizeof(float));
                add_bias_rows(dst, in_node_b, N_NODE, D);
            }
            gemm_nt(B * N_HEX, D, 8, 1.0f, hex_in.data(), 8, in_hex_w, 8, 0.0f, u.data(), D);
            for (int b = 0; b < B; ++b) {
                float* dst = t.data() + (size_t(b) * N_TOK + N_NODE) * D;
                std::memcpy(dst, u.data() + size_t(b) * N_HEX * D, N_HEX * D * sizeof(float));
                add_bias_rows(dst, in_hex_b, N_HEX, D);
            }
            gemm_nt(B * N_SEAT, D, 32, 1.0f, seat_in.data(), 32, in_seat_w, 32, 0.0f, u.data(), D);
            for (int b = 0; b < B; ++b) {
                float* dst = t.data() + (size_t(b) * N_TOK + N_NODE + N_HEX) * D;
                std::memcpy(dst, u.data() + size_t(b) * N_SEAT * D, N_SEAT * D * sizeof(float));
                add_bias_rows(dst, in_seat_b, N_SEAT, D);
            }
            gemm_nt(B, D, 141, 1.0f, glob_in.data(), 141, in_glob_w, 141, 0.0f, u.data(), D);
            for (int b = 0; b < B; ++b) {
                float* dst = t.data() + (size_t(b) * N_TOK + N_TOK - 1) * D;
                std::memcpy(dst, u.data() + size_t(b) * D, D * sizeof(float));
                add_bias_rows(dst, in_glob_b, 1, D);
                float* tb = t.data() + size_t(b) * N_TOK * D;
                for (int i = 0; i < N_TOK * D; ++i) tb[i] += pos[i];
            }
        }
    }

    void cosine_score_masked(const float* tok, int n_ent, const float* q, float scale,
                             float* out_add, const uint8_t* mask_slice,
                             bool reuse_norm_buf, bool populate_norm_buf) {
        float qn2 = dot_f32(q, q, D);
        float inv_q = scale / std::max(std::sqrt(qn2), 1e-12f);
        float q_scaled[D];
        for (int i = 0; i < D; ++i) q_scaled[i] = q[i] * inv_q;

        if (mask_slice != nullptr) {
            for (int i = 0; i < n_ent; ++i) {
                if (!mask_slice[i]) continue;
                const float* ti = tok + i * D;
                float n2 = dot_f32(ti, ti, D);
                float inv = 1.0f / std::max(std::sqrt(n2), 1e-12f);
                out_add[i] += dot_f32(ti, q_scaled, D) * inv;
            }
            return;
        }
        if (!reuse_norm_buf) {
            for (int i = 0; i < n_ent; ++i) {
                const float* ti = tok + i * D;
                float n2 = dot_f32(ti, ti, D);
                float inv = 1.0f / std::max(std::sqrt(n2), 1e-12f);
                float* dst = norm_tok.data() + i * D;
                for (int c = 0; c < D; ++c) dst[c] = ti[c] * inv;
            }
        }
        (void)populate_norm_buf;
        gemv_n(n_ent, D, 1.0f, norm_tok.data(), D, q_scaled, 1.0f, out_add);
    }

    void forward_batch(int B, const float* obs_batch, const float* h_in,
                       const uint8_t* legal_masks, float* logits_out, float* h_out) {
        ensure_batch(B);
        build_tokens(B, obs_batch);

        const int BT = B * N_TOK;
        const float inv_sqrt_dh = 1.0f / std::sqrt(float(DH));

        for (int l = 0; l < N_LAYERS; ++l) {
            const LayerW& L = layers[l];
            layernorm_rows(t.data(), u.data(), L.ln1_w, L.ln1_b, BT, D);
            gemm_nt(BT, 3 * D, D, 1.0f, u.data(), D, L.qkv_w, D, 0.0f, qkv.data(), 3 * D);
            add_bias_rows(qkv.data(), L.qkv_b, BT, 3 * D);

            for (int b = 0; b < B; ++b) {
                const float* qkv_b = qkv.data() + size_t(b) * N_TOK * (3 * D);
                float* attn_b = attn.data() + size_t(b) * N_TOK * D;
                for (int h = 0; h < H; ++h) {
                    // Pack contiguous [78, 32] Q/K/V slices in L1 for fast contiguous AMX GEMM.
                    for (int tok = 0; tok < N_TOK; ++tok) {
                        const float* row = qkv_b + tok * (3 * D);
                        std::memcpy(q_h.data() + tok * DH, row + 0 * D + h * DH, DH * sizeof(float));
                        std::memcpy(k_h.data() + tok * DH, row + 1 * D + h * DH, DH * sizeof(float));
                        std::memcpy(v_h.data() + tok * DH, row + 2 * D + h * DH, DH * sizeof(float));
                    }
                    const float* bh = rel_bias_mat + h * N_TOK * N_TOK;
                    std::memcpy(scores.data(), bh, N_TOK * N_TOK * sizeof(float));
                    gemm_nt(N_TOK, N_TOK, DH, inv_sqrt_dh, q_h.data(), DH, k_h.data(), DH,
                            1.0f, scores.data(), N_TOK);
                    softmax_78(scores.data());
                    gemm_nn(N_TOK, DH, N_TOK, 1.0f, scores.data(), N_TOK, v_h.data(), DH,
                            0.0f, attn_h.data(), DH);
                    for (int tok = 0; tok < N_TOK; ++tok) {
                        std::memcpy(attn_b + tok * D + h * DH, attn_h.data() + tok * DH, DH * sizeof(float));
                    }
                }
            }

            gemm_nt(BT, D, D, 1.0f, attn.data(), D, L.proj_w, D, 0.0f, u.data(), D);
            add_residual_bias(t.data(), u.data(), L.proj_b, BT, D);

            layernorm_rows(t.data(), u.data(), L.ln2_w, L.ln2_b, BT, D);
            gemm_nt(BT, FF, D, 1.0f, u.data(), D, L.ff1_w, D, 0.0f, ff.data(), FF);
            add_bias_rows(ff.data(), L.ff1_b, BT, FF);
            gelu_inplace(ff.data(), BT * FF);
            gemm_nt(BT, D, FF, 1.0f, ff.data(), FF, L.ff2_w, FF, 0.0f, u.data(), D);
            add_residual_bias(t.data(), u.data(), L.ff2_b, BT, D);
        }

        layernorm_rows(t.data(), t.data(), out_norm_w, out_norm_b, BT, D);

        // Pool [t_glob, t_self, mean(t_node), mean(t_hex)] -> [B, 768]
        const float inv_node = 1.0f / float(N_NODE);
        const float inv_hex = 1.0f / float(N_HEX);
        for (int b = 0; b < B; ++b) {
            const float* tb = t.data() + size_t(b) * N_TOK * D;
            float* pb = pooled.data() + size_t(b) * READ_W;
            std::memcpy(pb + 0 * D, tb + 77 * D, D * sizeof(float));
            std::memcpy(pb + 1 * D, tb + 73 * D, D * sizeof(float));
            std::memset(pb + 2 * D, 0, D * sizeof(float));
            for (int n = 0; n < N_NODE; ++n) {
                const float* tn = tb + n * D;
                for (int k = 0; k < D; ++k) pb[2 * D + k] += tn[k];
            }
            for (int k = 0; k < D; ++k) pb[2 * D + k] *= inv_node;
            std::memset(pb + 3 * D, 0, D * sizeof(float));
            for (int h = 0; h < N_HEX; ++h) {
                const float* th = tb + (N_NODE + h) * D;
                for (int k = 0; k < D; ++k) pb[3 * D + k] += th[k];
            }
            for (int k = 0; k < D; ++k) pb[3 * D + k] *= inv_hex;
        }

        // Readout + ReLU + read_norm
        if (B == 1) {
            gemv_n(READ_W, READ_W, 1.0f, readout_w, READ_W, pooled.data(), 0.0f, z_pre.data());
        } else {
            gemm_nt(B, READ_W, READ_W, 1.0f, pooled.data(), READ_W, readout_w, READ_W, 0.0f, z_pre.data(), READ_W);
        }
        for (int b = 0; b < B; ++b) {
            float* zp = z_pre.data() + size_t(b) * READ_W;
            for (int i = 0; i < READ_W; ++i) {
                float v = zp[i] + readout_b[i];
                zp[i] = v > 0.0f ? v : 0.0f;
            }
        }
        layernorm_rows(z_pre.data(), z.data(), read_norm_w, read_norm_b, B, READ_W);

        // GRUCell
        if (B == 1) {
            gemv_n(3 * GRU_H, READ_W, 1.0f, gru_w_ih, READ_W, z.data(), 0.0f, gi.data());
            gemv_n(3 * GRU_H, GRU_H, 1.0f, gru_w_hh, GRU_H, h_in, 0.0f, gh.data());
        } else {
            gemm_nt(B, 3 * GRU_H, READ_W, 1.0f, z.data(), READ_W, gru_w_ih, READ_W, 0.0f, gi.data(), 3 * GRU_H);
            gemm_nt(B, 3 * GRU_H, GRU_H, 1.0f, h_in, GRU_H, gru_w_hh, GRU_H, 0.0f, gh.data(), 3 * GRU_H);
        }
        for (int b = 0; b < B; ++b) {
            const float* gib = gi.data() + size_t(b) * 3 * GRU_H;
            const float* ghb = gh.data() + size_t(b) * 3 * GRU_H;
            const float* hb = h_in + size_t(b) * GRU_H;
            float* ho = h_out + size_t(b) * GRU_H;
            for (int i = 0; i < GRU_H; ++i) {
                float r = 1.0f / (1.0f + std::exp(-(gib[i] + gru_b_ih[i] + ghb[i] + gru_b_hh[i])));
                float u_g = 1.0f / (1.0f + std::exp(-(gib[GRU_H + i] + gru_b_ih[GRU_H + i] + ghb[GRU_H + i] + gru_b_hh[GRU_H + i])));
                float n_g = std::tanh(gib[2 * GRU_H + i] + gru_b_ih[2 * GRU_H + i] + r * (ghb[2 * GRU_H + i] + gru_b_hh[2 * GRU_H + i]));
                ho[i] = (1.0f - u_g) * n_g + u_g * hb[i];
            }
        }

        // Policy + entity heads (with exact mask-gated pruning when legal_masks != nullptr).
        for (int b = 0; b < B; ++b) {
            std::memcpy(c.data() + size_t(b) * HEAD_IN, z.data() + size_t(b) * READ_W, READ_W * sizeof(float));
            std::memcpy(c.data() + size_t(b) * HEAD_IN + READ_W, h_out + size_t(b) * GRU_H, GRU_H * sizeof(float));
        }

        if (legal_masks == nullptr) {
            if (B == 1) {
                gemv_n(N_ACT, HEAD_IN, 1.0f, policy_w, HEAD_IN, c.data(), 0.0f, logits_out);
            } else {
                gemm_nt(B, N_ACT, HEAD_IN, 1.0f, c.data(), HEAD_IN, policy_w, HEAD_IN, 0.0f, logits_out, N_ACT);
            }
            add_bias_rows(logits_out, policy_b, B, N_ACT);
        }

        float q_ent[D];
        for (int b = 0; b < B; ++b) {
            const uint8_t* m = (legal_masks != nullptr) ? (legal_masks + size_t(b) * N_ACT) : nullptr;
            float* lb = logits_out + size_t(b) * N_ACT;
            const float* cb = c.data() + size_t(b) * HEAD_IN;
            const float* tb = t.data() + size_t(b) * N_TOK * D;

            bool need_settle = true, need_city = true, need_road = true, need_robber = true;
            if (m != nullptr) {
                int n_leg = 0;
                int single_a = -1;
                need_settle = need_city = need_road = need_robber = false;
                for (int a = 0; a < N_ACT; ++a) {
                    if (m[a]) {
                        ++n_leg;
                        single_a = a;
                        if (a < 54) need_settle = true;
                        else if (a < 108) need_city = true;
                        else if (a < 180) need_road = true;
                        else if (a >= 187 && a < 206) need_robber = true;
                    }
                }
                if (n_leg <= 1) {
                    // Forced move: GRU hidden state is already updated; skip all heads.
                    for (int a = 0; a < N_ACT; ++a) lb[a] = -1e30f;
                    if (single_a >= 0) lb[single_a] = 0.0f;
                    continue;
                }
                // Sparse policy_head: compute ONLY legal rows (avg ~12/286).
                for (int a = 0; a < N_ACT; ++a) {
                    if (m[a]) {
                        lb[a] = dot_f32(policy_w + size_t(a) * HEAD_IN, cb, HEAD_IN) + policy_b[a];
                    } else {
                        lb[a] = -1e30f;
                    }
                }
            }

            bool node_norm_done = false;
            if (need_settle) {
                gemv_n(D, HEAD_IN, 1.0f, q_settle_w, HEAD_IN, cb, 0.0f, q_ent);
                for (int i = 0; i < D; ++i) q_ent[i] += q_settle_b[i];
                cosine_score_masked(tb, N_NODE, q_ent, logit_scale[0], lb + 0, m ? m + 0 : nullptr, false, true);
                node_norm_done = (m == nullptr);
            }
            if (need_city) {
                gemv_n(D, HEAD_IN, 1.0f, q_city_w, HEAD_IN, cb, 0.0f, q_ent);
                for (int i = 0; i < D; ++i) q_ent[i] += q_city_b[i];
                cosine_score_masked(tb, N_NODE, q_ent, logit_scale[1], lb + 54, m ? m + 54 : nullptr, node_norm_done, false);
            }
            if (need_road) {
                gemv_n(D, HEAD_IN, 1.0f, q_road_w, HEAD_IN, cb, 0.0f, q_ent);
                for (int i = 0; i < D; ++i) q_ent[i] += q_road_b[i];
                if (m != nullptr) {
                    float qn2 = dot_f32(q_ent, q_ent, D);
                    float inv_q = logit_scale[2] / std::max(std::sqrt(qn2), 1e-12f);
                    float q_sc[D];
                    for (int i = 0; i < D; ++i) q_sc[i] = q_ent[i] * inv_q;
                    float te[D];
                    for (int e = 0; e < N_EDGE; ++e) {
                        if (!m[108 + e]) continue;
                        const float* ta = tb + EDGE_TO_NODE[e][0] * D;
                        const float* t2 = tb + EDGE_TO_NODE[e][1] * D;
                        for (int k = 0; k < D; ++k) te[k] = ta[k] + t2[k];
                        float n2 = dot_f32(te, te, D);
                        lb[108 + e] += dot_f32(te, q_sc, D) / std::max(std::sqrt(n2), 1e-12f);
                    }
                } else {
                    for (int e = 0; e < N_EDGE; ++e) {
                        const float* ta = tb + EDGE_TO_NODE[e][0] * D;
                        const float* t2 = tb + EDGE_TO_NODE[e][1] * D;
                        float* te = edge_tok.data() + e * D;
                        for (int k = 0; k < D; ++k) te[k] = ta[k] + t2[k];
                    }
                    cosine_score_masked(edge_tok.data(), N_EDGE, q_ent, logit_scale[2], lb + 108, nullptr, false, false);
                }
            }
            if (need_robber) {
                gemv_n(D, HEAD_IN, 1.0f, q_robber_w, HEAD_IN, cb, 0.0f, q_ent);
                for (int i = 0; i < D; ++i) q_ent[i] += q_robber_b[i];
                cosine_score_masked(tb + N_NODE * D, N_HEX, q_ent, logit_scale[3], lb + 187,
                                    m ? m + 187 : nullptr, false, false);
            }
        }
    }
};

}  // namespace

extern "C" {

// Tensor pointer order (77 pointers, matching TENSOR_KEYS in goodsettler_accel.py):
//   0..7:   in_node.{w,b}, in_hex.{w,b}, in_seat.{w,b}, in_global.{w,b}
//   8..9:   pos, rel_bias
//   10..57: 4 layers x (ln1, qkv, proj, ln2, ff1, ff2) x {w,b}  [48 ptrs]
//   58..63: out_norm.{w,b}, readout.{w,b}, read_norm.{w,b}
//   64..67: gru.{weight_ih, bias_ih, weight_hh, bias_hh}
//   68..77: policy_head.{w,b}, q_settle.{w,b}, q_city.{w,b}, q_road.{w,b}, q_robber.{w,b}
//   78:     logit_scale
void* gs_accel_create(const float** ptrs) {
    auto* eng = new GsEngine();
    int k = 0;
    eng->in_node_w = ptrs[k++]; eng->in_node_b = ptrs[k++];
    eng->in_hex_w  = ptrs[k++]; eng->in_hex_b  = ptrs[k++];
    eng->in_seat_w = ptrs[k++]; eng->in_seat_b = ptrs[k++];
    eng->in_glob_w = ptrs[k++]; eng->in_glob_b = ptrs[k++];
    eng->pos = ptrs[k++];
    const float* rel_bias_raw = ptrs[k++];
    for (int l = 0; l < N_LAYERS; ++l) {
        eng->layers[l].ln1_w  = ptrs[k++]; eng->layers[l].ln1_b  = ptrs[k++];
        eng->layers[l].qkv_w  = ptrs[k++]; eng->layers[l].qkv_b  = ptrs[k++];
        eng->layers[l].proj_w = ptrs[k++]; eng->layers[l].proj_b = ptrs[k++];
        eng->layers[l].ln2_w  = ptrs[k++]; eng->layers[l].ln2_b  = ptrs[k++];
        eng->layers[l].ff1_w  = ptrs[k++]; eng->layers[l].ff1_b  = ptrs[k++];
        eng->layers[l].ff2_w  = ptrs[k++]; eng->layers[l].ff2_b  = ptrs[k++];
    }
    eng->out_norm_w  = ptrs[k++]; eng->out_norm_b  = ptrs[k++];
    eng->readout_w   = ptrs[k++]; eng->readout_b   = ptrs[k++];
    eng->read_norm_w = ptrs[k++]; eng->read_norm_b = ptrs[k++];
    eng->gru_w_ih    = ptrs[k++]; eng->gru_b_ih    = ptrs[k++];
    eng->gru_w_hh    = ptrs[k++]; eng->gru_b_hh    = ptrs[k++];
    eng->policy_w    = ptrs[k++]; eng->policy_b    = ptrs[k++];
    eng->q_settle_w  = ptrs[k++]; eng->q_settle_b  = ptrs[k++];
    eng->q_city_w    = ptrs[k++]; eng->q_city_b    = ptrs[k++];
    eng->q_road_w    = ptrs[k++]; eng->q_road_b    = ptrs[k++];
    eng->q_robber_w  = ptrs[k++]; eng->q_robber_b  = ptrs[k++];
    const float* ls_raw = ptrs[k++];
    for (int i = 0; i < 4; ++i) eng->logit_scale[i] = std::max(0.0f, std::min(15.0f, ls_raw[i]));
    eng->init_rel_bias(rel_bias_raw);
    eng->ensure_batch(1);
    return eng;
}

void gs_accel_destroy(void* handle) {
    delete static_cast<GsEngine*>(handle);
}

void gs_accel_pack_features(int B, const float* obs_batch, float* feat_out) {
    for (int b = 0; b < B; ++b) {
        compute_features_one(obs_batch + size_t(b) * OBS_DIM, feat_out + size_t(b) * FEAT_DIM);
    }
}

void gs_accel_forward_batch(void* handle, int B, const float* obs_batch, const float* h_in,
                            const uint8_t* legal_masks, float* logits_out, float* h_out) {
    static_cast<GsEngine*>(handle)->forward_batch(B, obs_batch, h_in, legal_masks, logits_out, h_out);
}

int gs_accel_has_accelerate(void) {
#ifdef __APPLE__
    return 1;
#else
    return 0;
#endif
}

}  // extern "C"
