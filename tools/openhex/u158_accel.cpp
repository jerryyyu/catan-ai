// In-process FP32 C++17 / Apple Accelerate engine for JointModel (u158, width=64).
// Exact mathematical parity with scripts/joint_model.py (GraphPolicyValue + JointModel):
//   - Input projection with pre-folded node_base = project.bias + kind[node_type] + node_position
//   - 2 post-norm ReLU TransformerEncoderLayers with CSR sparse local attention (818/22500 active edges)
//   - 1 post-norm ReLU global TransformerEncoderLayer over unpadded [150 nodes, active history tokens],
//     computing Q/attention/FFN only for unique active action nodes + GLOBAL, with single-entry root cache
//   - GELU policy head (exact erff) with split W_act / W_ctx projection + log_softmax

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define U158_HAS_ACCELERATE 1
#else
#define U158_HAS_ACCELERATE 0
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define U158_HAS_NEON 1
#else
#define U158_HAS_NEON 0
#endif

namespace {

constexpr int N_HEXES = 19;
constexpr int N_VERTICES = 54;
constexpr int N_EDGES = 72;
constexpr int N_PLAYERS = 4;
constexpr int N_GLOBAL = N_HEXES + N_VERTICES + N_EDGES + N_PLAYERS;  // 149
constexpr int N_NODES = N_GLOBAL + 1;                                  // 150
constexpr int F_IN = 35;
constexpr int D = 64;
constexpr int HEADS = 4;
constexpr int HD = D / HEADS;                                          // 16
constexpr int FFN = 128;
constexpr int MAX_HIST = 48;
constexpr int MAX_GLOBAL = N_NODES + MAX_HIST;                         // 198
constexpr int VOCAB = 4096;
constexpr int N_KINDS = 15;
constexpr int N_RES = 6;
constexpr int N_CARDS = 6;
constexpr int N_BUNDLE = 10;
constexpr int N_HEADS_OUT = 5;
constexpr int ACTION_COLS = 16;
constexpr float ATTN_SCALE = 0.25f;  // 1.0f / sqrt(16.0f)
constexpr float LN_EPS = 1e-5f;
constexpr float INV_SQRT2 = 0.7071067811865475244f;

// C = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N] (row-major)
static inline void sgemm_nt(int M, int N, int K,
                            float alpha, const float* A, int lda,
                            const float* B, int ldb,
                            float beta, float* C, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if U158_HAS_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int m = 0; m < M; ++m) {
        const float* a = A + m * lda;
        float* c = C + m * ldc;
        for (int n = 0; n < N; ++n) {
            const float* b = B + n * ldb;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += a[k] * b[k];
            c[n] = (beta == 0.0f) ? (alpha * acc) : (alpha * acc + beta * c[n]);
        }
    }
#endif
}

// C = alpha * A[M, K] @ B[K, N] + beta * C[M, N] (row-major)
static inline void sgemm_nn(int M, int N, int K,
                            float alpha, const float* A, int lda,
                            const float* B, int ldb,
                            float beta, float* C, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return;
#if U158_HAS_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
    for (int m = 0; m < M; ++m) {
        const float* a = A + m * lda;
        float* c = C + m * ldc;
        if (beta == 0.0f) {
            std::memset(c, 0, sizeof(float) * static_cast<size_t>(N));
        } else if (beta != 1.0f) {
            for (int n = 0; n < N; ++n) c[n] *= beta;
        }
        for (int k = 0; k < K; ++k) {
            float av = alpha * a[k];
            const float* b = B + k * ldb;
            for (int n = 0; n < N; ++n) c[n] += av * b[n];
        }
    }
#endif
}

static inline float dot16(const float* a, const float* b) {
#if U158_HAS_NEON
    float32x4_t s0 = vmulq_f32(vld1q_f32(a), vld1q_f32(b));
    float32x4_t s1 = vmulq_f32(vld1q_f32(a + 4), vld1q_f32(b + 4));
    float32x4_t s2 = vmulq_f32(vld1q_f32(a + 8), vld1q_f32(b + 8));
    float32x4_t s3 = vmulq_f32(vld1q_f32(a + 12), vld1q_f32(b + 12));
    float32x4_t sum = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    return vaddvq_f32(sum);
#else
    float s = 0.0f;
    for (int i = 0; i < HD; ++i) s += a[i] * b[i];
    return s;
#endif
}

static inline void fma16(float* dst, float weight, const float* src) {
#if U158_HAS_NEON
    float32x4_t w = vdupq_n_f32(weight);
    vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), w, vld1q_f32(src)));
    vst1q_f32(dst + 4, vfmaq_f32(vld1q_f32(dst + 4), w, vld1q_f32(src + 4)));
    vst1q_f32(dst + 8, vfmaq_f32(vld1q_f32(dst + 8), w, vld1q_f32(src + 8)));
    vst1q_f32(dst + 12, vfmaq_f32(vld1q_f32(dst + 12), w, vld1q_f32(src + 12)));
#else
    for (int i = 0; i < HD; ++i) dst[i] += weight * src[i];
#endif
}

static inline void add_bias_rows(float* x, int n_rows, int cols, const float* bias) {
    for (int r = 0; r < n_rows; ++r) {
        float* row = x + r * cols;
        for (int c = 0; c < cols; ++c) row[c] += bias[c];
    }
}

static inline void add_bias_relu_rows(float* x, int n_rows, int cols, const float* bias) {
    for (int r = 0; r < n_rows; ++r) {
        float* row = x + r * cols;
        for (int c = 0; c < cols; ++c) {
            float v = row[c] + bias[c];
            row[c] = v > 0.0f ? v : 0.0f;
        }
    }
}

static inline void residual_layer_norm(float* x, const float* addend, int n_rows,
                                       const float* w, const float* b) {
    for (int r = 0; r < n_rows; ++r) {
        float* row = x + r * D;
        const float* a = addend + r * D;
        float sum = 0.0f;
        for (int c = 0; c < D; ++c) {
            float v = row[c] + a[c];
            row[c] = v;
            sum += v;
        }
        float mean = sum * (1.0f / static_cast<float>(D));
        float var = 0.0f;
        for (int c = 0; c < D; ++c) {
            float d = row[c] - mean;
            var += d * d;
        }
        float inv = 1.0f / std::sqrt(var * (1.0f / static_cast<float>(D)) + LN_EPS);
        for (int c = 0; c < D; ++c) {
            row[c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
}

struct TransformerLayerWeights {
    std::vector<float> in_proj_w;   // (192, 64)
    std::vector<float> in_proj_b;   // (192,)
    std::vector<float> out_proj_w;  // (64, 64)
    std::vector<float> out_proj_b;  // (64,)
    std::vector<float> lin1_w;      // (128, 64)
    std::vector<float> lin1_b;      // (128,)
    std::vector<float> lin2_w;      // (64, 128)
    std::vector<float> lin2_b;      // (64,)
    std::vector<float> norm1_w;     // (64,)
    std::vector<float> norm1_b;     // (64,)
    std::vector<float> norm2_w;     // (64,)
    std::vector<float> norm2_b;     // (64,)
};

static void copy_vec(std::vector<float>& dst, const float* src, size_t n) {
    dst.assign(src, src + n);
}

static void load_layer(TransformerLayerWeights& dst, const float* const* p) {
    copy_vec(dst.in_proj_w, p[0], 3 * D * D);
    copy_vec(dst.in_proj_b, p[1], 3 * D);
    copy_vec(dst.out_proj_w, p[2], D * D);
    copy_vec(dst.out_proj_b, p[3], D);
    copy_vec(dst.lin1_w, p[4], FFN * D);
    copy_vec(dst.lin1_b, p[5], FFN);
    copy_vec(dst.lin2_w, p[6], D * FFN);
    copy_vec(dst.lin2_b, p[7], D);
    copy_vec(dst.norm1_w, p[8], D);
    copy_vec(dst.norm1_b, p[9], D);
    copy_vec(dst.norm2_w, p[10], D);
    copy_vec(dst.norm2_b, p[11], D);
}

}  // namespace

struct U158AccelEngine {
    // CSR adjacency for local layers
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;

    // Input projection & static folded node_base[150, 64]
    std::vector<float> project_w;      // (64, 35)
    std::vector<float> node_base;      // (150, 64) = project.bias + kind[node_type] + node_position
    std::vector<float> history_w;      // (4096, 64)
    std::vector<float> history_pos;    // (48, 64)

    TransformerLayerWeights local[2];
    TransformerLayerWeights global;

    // Policy head
    std::vector<float> action_kind_w;  // (15, 64)
    std::vector<float> resources_w;    // (6, 64)
    std::vector<float> second_res_w;   // (6, 64)
    std::vector<float> card_w;         // (6, 64)
    std::vector<float> bundle_w;       // (64, 10)
    std::vector<float> policy0_w_act;  // (64, 64) left half of policy.0.weight
    std::vector<float> policy0_w_ctx;  // (64, 64) right half of policy.0.weight
    std::vector<float> policy0_b;      // (64,)
    std::vector<float> policy2_w;      // (5, 64)
    std::vector<float> policy2_b;      // (5,)

    // Scratch buffers (single-threaded per engine instance)
    std::vector<float> buf_nodes;      // (150, 64)
    std::vector<float> buf_qkv;        // (150, 192)
    std::vector<float> buf_attn;       // (150, 64)
    std::vector<float> buf_out;        // (150, 64)
    std::vector<float> buf_ffn;        // (150, 128)
    std::vector<float> buf_gseq;       // (198, 64)
    std::vector<float> buf_gkv;        // (198, 128)
    std::vector<float> buf_xneed;      // (150, 64)
    std::vector<float> buf_qneed;      // (150, 64)
    std::vector<float> buf_qhead;      // (150, 16)
    std::vector<float> buf_scores;     // (150, 198)
    std::vector<float> buf_ahead;      // (150, 16)
    std::vector<float> buf_aneed;      // (150, 64)
    std::vector<float> buf_act;        // (N, 64)
    std::vector<float> buf_hid;        // (N, 64)

    // Single-entry root cache: avoids re-running local + global KV when (graph, hist) repeats
    bool cache_valid = false;
    int cached_L = 0;
    std::vector<float> cached_graph;        // (150 * 35)
    std::vector<int32_t> cached_hist;       // (48)
    std::vector<float> cached_post_local;   // (150, 64)
    std::vector<float> cached_K_h;          // (4, 198, 16)
    std::vector<float> cached_V_h;          // (4, 198, 16)
    std::vector<float> cached_tokens;       // (150, 64)
    uint8_t cached_token_valid[N_NODES]{};
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;

    void init_scratch() {
        buf_nodes.resize(N_NODES * D);
        buf_qkv.resize(N_NODES * 3 * D);
        buf_attn.resize(N_NODES * D);
        buf_out.resize(N_NODES * D);
        buf_ffn.resize(N_NODES * FFN);
        buf_gseq.resize(MAX_GLOBAL * D);
        buf_gkv.resize(MAX_GLOBAL * 2 * D);
        buf_xneed.resize(N_NODES * D);
        buf_qneed.resize(N_NODES * D);
        buf_qhead.resize(N_NODES * HD);
        buf_scores.resize(N_NODES * MAX_GLOBAL);
        buf_ahead.resize(N_NODES * HD);
        buf_aneed.resize(N_NODES * D);
        cached_graph.resize(N_NODES * F_IN);
        cached_hist.resize(MAX_HIST);
        cached_post_local.resize(N_NODES * D);
        cached_K_h.resize(HEADS * MAX_GLOBAL * HD);
        cached_V_h.resize(HEADS * MAX_GLOBAL * HD);
        cached_tokens.resize(N_NODES * D);
    }

    void run_local_layer(const TransformerLayerWeights& lw, float* x) {
        // QKV = x @ in_proj_w^T + in_proj_b
        sgemm_nt(N_NODES, 3 * D, D, 1.0f, x, D, lw.in_proj_w.data(), D, 0.0f, buf_qkv.data(), 3 * D);
        add_bias_rows(buf_qkv.data(), N_NODES, 3 * D, lw.in_proj_b.data());

        // Sparse CSR multi-head attention
        float scores[N_NODES];
        for (int i = 0; i < N_NODES; ++i) {
            const int start = row_ptr[i];
            const int end = row_ptr[i + 1];
            const int deg = end - start;
            const float* qi_base = buf_qkv.data() + i * 3 * D;
            float* out_i = buf_attn.data() + i * D;
            for (int h = 0; h < HEADS; ++h) {
                const float* q = qi_base + h * HD;
                float max_s = -std::numeric_limits<float>::infinity();
                for (int k = 0; k < deg; ++k) {
                    const int j = col_idx[start + k];
                    const float* kj = buf_qkv.data() + j * 3 * D + D + h * HD;
                    float s = ATTN_SCALE * dot16(q, kj);
                    scores[k] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int k = 0; k < deg; ++k) {
                    float e = std::exp(scores[k] - max_s);
                    scores[k] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                float* oh = out_i + h * HD;
                std::memset(oh, 0, sizeof(float) * HD);
                for (int k = 0; k < deg; ++k) {
                    const int j = col_idx[start + k];
                    const float* vj = buf_qkv.data() + j * 3 * D + 2 * D + h * HD;
                    fma16(oh, scores[k] * inv_sum, vj);
                }
            }
        }

        // out_proj + residual + norm1
        sgemm_nt(N_NODES, D, D, 1.0f, buf_attn.data(), D, lw.out_proj_w.data(), D, 0.0f, buf_out.data(), D);
        add_bias_rows(buf_out.data(), N_NODES, D, lw.out_proj_b.data());
        residual_layer_norm(x, buf_out.data(), N_NODES, lw.norm1_w.data(), lw.norm1_b.data());

        // FFN + residual + norm2
        sgemm_nt(N_NODES, FFN, D, 1.0f, x, D, lw.lin1_w.data(), D, 0.0f, buf_ffn.data(), FFN);
        add_bias_relu_rows(buf_ffn.data(), N_NODES, FFN, lw.lin1_b.data());
        sgemm_nt(N_NODES, D, FFN, 1.0f, buf_ffn.data(), FFN, lw.lin2_w.data(), FFN, 0.0f, buf_out.data(), D);
        add_bias_rows(buf_out.data(), N_NODES, D, lw.lin2_b.data());
        residual_layer_norm(x, buf_out.data(), N_NODES, lw.norm2_w.data(), lw.norm2_b.data());
    }

    int prepare_root(const float* graph, const int32_t* hist) {
        for (int t = 0; t < MAX_HIST; ++t) {
            if (hist[t] < 0 || hist[t] >= VOCAB) return -1;
        }
        if (cache_valid
            && std::memcmp(graph, cached_graph.data(), sizeof(float) * N_NODES * F_IN) == 0
            && std::memcmp(hist, cached_hist.data(), sizeof(int32_t) * MAX_HIST) == 0) {
            ++cache_hits;
            return 0;
        }
        ++cache_misses;

        // Input projection: nodes = graph @ project_w^T + node_base
        std::memcpy(buf_nodes.data(), node_base.data(), sizeof(float) * N_NODES * D);
        sgemm_nt(N_NODES, D, F_IN, 1.0f, graph, F_IN, project_w.data(), F_IN, 1.0f, buf_nodes.data(), D);

        // Two sparse local layers
        run_local_layer(local[0], buf_nodes.data());
        run_local_layer(local[1], buf_nodes.data());

        // Save post-local nodes for active-node global queries
        std::memcpy(cached_post_local.data(), buf_nodes.data(), sizeof(float) * N_NODES * D);

        // Build unpadded global sequence [nodes[0..149], active history tokens]
        std::memcpy(buf_gseq.data(), buf_nodes.data(), sizeof(float) * N_NODES * D);
        int L = N_NODES;
        for (int t = 0; t < MAX_HIST; ++t) {
            const int tok = hist[t];
            if (tok == 0) continue;
            const float* hw = history_w.data() + static_cast<size_t>(tok) * D;
            const float* hp = history_pos.data() + static_cast<size_t>(t) * D;
            float* dst = buf_gseq.data() + static_cast<size_t>(L) * D;
            for (int c = 0; c < D; ++c) dst[c] = hw[c] + hp[c];
            ++L;
        }

        // Compute K, V for all L unpadded tokens in one GEMM
        const float* kv_w = global.in_proj_w.data() + D * D;  // rows 64..191
        const float* kv_b = global.in_proj_b.data() + D;
        sgemm_nt(L, 2 * D, D, 1.0f, buf_gseq.data(), D, kv_w, D, 0.0f, buf_gkv.data(), 2 * D);
        add_bias_rows(buf_gkv.data(), L, 2 * D, kv_b);

        // Pack K_h[h, L, 16] and V_h[h, L, 16] for fast per-head GEMMs
        for (int h = 0; h < HEADS; ++h) {
            float* kh = cached_K_h.data() + static_cast<size_t>(h) * L * HD;
            float* vh = cached_V_h.data() + static_cast<size_t>(h) * L * HD;
            for (int t = 0; t < L; ++t) {
                const float* row = buf_gkv.data() + static_cast<size_t>(t) * 2 * D;
                std::memcpy(kh + static_cast<size_t>(t) * HD, row + h * HD, sizeof(float) * HD);
                std::memcpy(vh + static_cast<size_t>(t) * HD, row + D + h * HD, sizeof(float) * HD);
            }
        }

        std::memcpy(cached_graph.data(), graph, sizeof(float) * N_NODES * F_IN);
        std::memcpy(cached_hist.data(), hist, sizeof(int32_t) * MAX_HIST);
        cached_L = L;
        std::memset(cached_token_valid, 0, sizeof(cached_token_valid));
        cache_valid = true;
        return 0;
    }

    void compute_global_nodes(const int* need, int M) {
        if (M <= 0) return;
        const int L = cached_L;

        // Gather X_need[M, 64]
        for (int m = 0; m < M; ++m) {
            std::memcpy(buf_xneed.data() + m * D,
                        cached_post_local.data() + need[m] * D,
                        sizeof(float) * D);
        }

        // Q_need[M, 64] = X_need @ W_q^T + b_q
        sgemm_nt(M, D, D, 1.0f, buf_xneed.data(), D, global.in_proj_w.data(), D, 0.0f, buf_qneed.data(), D);
        add_bias_rows(buf_qneed.data(), M, D, global.in_proj_b.data());

        // Per-head scaled dot-product attention over all L unpadded keys/values
        for (int h = 0; h < HEADS; ++h) {
            for (int m = 0; m < M; ++m) {
                std::memcpy(buf_qhead.data() + m * HD, buf_qneed.data() + m * D + h * HD, sizeof(float) * HD);
            }
            const float* kh = cached_K_h.data() + static_cast<size_t>(h) * L * HD;
            const float* vh = cached_V_h.data() + static_cast<size_t>(h) * L * HD;

            sgemm_nt(M, L, HD, ATTN_SCALE, buf_qhead.data(), HD, kh, HD, 0.0f, buf_scores.data(), L);

            for (int m = 0; m < M; ++m) {
                float* srow = buf_scores.data() + m * L;
                float max_s = srow[0];
                for (int t = 1; t < L; ++t) {
                    if (srow[t] > max_s) max_s = srow[t];
                }
                float sum_e = 0.0f;
                for (int t = 0; t < L; ++t) {
                    float e = std::exp(srow[t] - max_s);
                    srow[t] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                for (int t = 0; t < L; ++t) srow[t] *= inv_sum;
            }

            sgemm_nn(M, HD, L, 1.0f, buf_scores.data(), L, vh, HD, 0.0f, buf_ahead.data(), HD);
            for (int m = 0; m < M; ++m) {
                std::memcpy(buf_aneed.data() + m * D + h * HD, buf_ahead.data() + m * HD, sizeof(float) * HD);
            }
        }

        // out_proj + residual + norm1
        sgemm_nt(M, D, D, 1.0f, buf_aneed.data(), D, global.out_proj_w.data(), D, 0.0f, buf_out.data(), D);
        add_bias_rows(buf_out.data(), M, D, global.out_proj_b.data());
        residual_layer_norm(buf_xneed.data(), buf_out.data(), M, global.norm1_w.data(), global.norm1_b.data());

        // FFN + residual + norm2
        sgemm_nt(M, FFN, D, 1.0f, buf_xneed.data(), D, global.lin1_w.data(), D, 0.0f, buf_ffn.data(), FFN);
        add_bias_relu_rows(buf_ffn.data(), M, FFN, global.lin1_b.data());
        sgemm_nt(M, D, FFN, 1.0f, buf_ffn.data(), FFN, global.lin2_w.data(), FFN, 0.0f, buf_out.data(), D);
        add_bias_rows(buf_out.data(), M, D, global.lin2_b.data());
        residual_layer_norm(buf_xneed.data(), buf_out.data(), M, global.norm2_w.data(), global.norm2_b.data());

        // Scatter into cache
        for (int m = 0; m < M; ++m) {
            const int idx = need[m];
            std::memcpy(cached_tokens.data() + idx * D, buf_xneed.data() + m * D, sizeof(float) * D);
            cached_token_valid[idx] = 1;
        }
    }

    int policy_log_probs(const float* graph, const int32_t* hist,
                         int n_actions, const int32_t* actions, float* out_log_probs) {
        if (n_actions <= 0) return -1;
        if (prepare_root(graph, hist) != 0) return -1;

        // Validate actions and gather missing active nodes (+ GLOBAL)
        uint8_t marked[N_NODES]{};
        int need[N_NODES];
        int M = 0;
        if (!cached_token_valid[N_GLOBAL]) {
            marked[N_GLOBAL] = 1;
            need[M++] = N_GLOBAL;
        }
        for (int a = 0; a < n_actions; ++a) {
            const int32_t* row = actions + static_cast<size_t>(a) * ACTION_COLS;
            const int node = row[0];
            const int kind = row[1];
            const int first = row[2];
            const int second = row[3];
            const int card = row[4];
            const int route = row[5];
            if (node < 0 || node >= N_NODES
                || kind < 0 || kind >= N_KINDS
                || first < 0 || first >= N_RES
                || second < 0 || second >= N_RES
                || card < 0 || card >= N_CARDS
                || route < 0 || route >= N_HEADS_OUT) {
                return -1;
            }
            if (!cached_token_valid[node] && !marked[node]) {
                marked[node] = 1;
                need[M++] = node;
            }
        }

        if (M > 0) compute_global_nodes(need, M);

        // Precompute ctx_proj = W_ctx @ tokens[GLOBAL] + policy.0.bias
        const float* ctx = cached_tokens.data() + N_GLOBAL * D;
        float ctx_proj[D];
        for (int r = 0; r < D; ++r) {
            const float* wc = policy0_w_ctx.data() + r * D;
            float acc = policy0_b[r];
            for (int c = 0; c < D; ++c) acc += wc[c] * ctx[c];
            ctx_proj[r] = acc;
        }

        // Build action embeddings [n_actions, 64]
        const size_t need_act = static_cast<size_t>(n_actions) * D;
        if (buf_act.size() < need_act) buf_act.resize(need_act);
        if (buf_hid.size() < need_act) buf_hid.resize(need_act);

        for (int a = 0; a < n_actions; ++a) {
            const int32_t* row = actions + static_cast<size_t>(a) * ACTION_COLS;
            const float* tok = cached_tokens.data() + row[0] * D;
            const float* kw = action_kind_w.data() + row[1] * D;
            const float* r1 = resources_w.data() + row[2] * D;
            const float* r2 = second_res_w.data() + row[3] * D;
            const float* cw = card_w.data() + row[4] * D;
            float* dst = buf_act.data() + static_cast<size_t>(a) * D;
            for (int c = 0; c < D; ++c) {
                dst[c] = tok[c] + kw[c] + r1[c] + r2[c] + cw[c];
            }
            // Add bundle linear projection only when non-zero (common fast path: all 0)
            bool has_bundle = false;
            for (int k = 0; k < N_BUNDLE; ++k) {
                if (row[6 + k] != 0) {
                    has_bundle = true;
                    break;
                }
            }
            if (has_bundle) {
                for (int c = 0; c < D; ++c) {
                    const float* bw = bundle_w.data() + c * N_BUNDLE;
                    float acc = 0.0f;
                    for (int k = 0; k < N_BUNDLE; ++k) {
                        const int v = row[6 + k];
                        if (v != 0) acc += bw[k] * static_cast<float>(v);
                    }
                    dst[c] += acc;
                }
            }
        }

        // hid = GELU(act @ W_act^T + ctx_proj)
        sgemm_nt(n_actions, D, D, 1.0f, buf_act.data(), D, policy0_w_act.data(), D, 0.0f, buf_hid.data(), D);
        for (int a = 0; a < n_actions; ++a) {
            float* h = buf_hid.data() + static_cast<size_t>(a) * D;
            for (int c = 0; c < D; ++c) {
                const float x = h[c] + ctx_proj[c];
                h[c] = 0.5f * x * (1.0f + std::erff(x * INV_SQRT2));
            }
        }

        // Route-selected logit + log_softmax
        float max_l = -std::numeric_limits<float>::infinity();
        for (int a = 0; a < n_actions; ++a) {
            const int route = actions[static_cast<size_t>(a) * ACTION_COLS + 5];
            const float* w2 = policy2_w.data() + route * D;
            const float* h = buf_hid.data() + static_cast<size_t>(a) * D;
            float logit = policy2_b[route];
            for (int c = 0; c < D; ++c) logit += w2[c] * h[c];
            out_log_probs[a] = logit;
            if (logit > max_l) max_l = logit;
        }
        double sum_e = 0.0;
        for (int a = 0; a < n_actions; ++a) {
            sum_e += std::exp(static_cast<double>(out_log_probs[a] - max_l));
        }
        const float log_z = max_l + static_cast<float>(std::log(sum_e));
        for (int a = 0; a < n_actions; ++a) {
            out_log_probs[a] -= log_z;
        }
        return 0;
    }

    int encode_all(const float* graph, const int32_t* hist, float* out_tokens_150x64) {
        if (prepare_root(graph, hist) != 0) return -1;
        int need[N_NODES];
        int M = 0;
        for (int i = 0; i < N_NODES; ++i) {
            if (!cached_token_valid[i]) need[M++] = i;
        }
        if (M > 0) compute_global_nodes(need, M);
        std::memcpy(out_tokens_150x64, cached_tokens.data(), sizeof(float) * N_NODES * D);
        return 0;
    }
};

extern "C" {

int u158_accel_has_accelerate() {
    return U158_HAS_ACCELERATE;
}

U158AccelEngine* u158_accel_create(const uint8_t* connected_150x150, const float* const* ptrs) {
    if (!connected_150x150 || !ptrs) return nullptr;
    for (int i = 0; i < 51; ++i) {
        if (!ptrs[i]) return nullptr;
    }

    auto* eng = new U158AccelEngine();
    eng->row_ptr.resize(N_NODES + 1);
    eng->row_ptr[0] = 0;
    for (int i = 0; i < N_NODES; ++i) {
        const uint8_t* row = connected_150x150 + i * N_NODES;
        for (int j = 0; j < N_NODES; ++j) {
            if (row[j]) eng->col_idx.push_back(j);
        }
        if (static_cast<int>(eng->col_idx.size()) == eng->row_ptr[i]) {
            delete eng;
            return nullptr;
        }
        eng->row_ptr[i + 1] = static_cast<int32_t>(eng->col_idx.size());
    }

    // Pre-fold node_base[i] = project.bias + kind[node_type[i]] + node_position[i]
    const float* node_pos = ptrs[0];
    const float* hist_pos = ptrs[1];
    const float* proj_w = ptrs[2];
    const float* proj_b = ptrs[3];
    const float* kind_w = ptrs[4];
    const float* hist_w = ptrs[5];

    copy_vec(eng->project_w, proj_w, D * F_IN);
    copy_vec(eng->history_w, hist_w, VOCAB * D);
    copy_vec(eng->history_pos, hist_pos, MAX_HIST * D);

    eng->node_base.resize(N_NODES * D);
    for (int i = 0; i < N_NODES; ++i) {
        int ntype = (i < N_HEXES) ? 0
                  : (i < N_HEXES + N_VERTICES) ? 1
                  : (i < N_HEXES + N_VERTICES + N_EDGES) ? 2
                  : (i < N_GLOBAL) ? 3
                  : 4;
        const float* kw = kind_w + ntype * D;
        const float* np = node_pos + i * D;
        float* dst = eng->node_base.data() + i * D;
        for (int c = 0; c < D; ++c) dst[c] = proj_b[c] + kw[c] + np[c];
    }

    load_layer(eng->local[0], ptrs + 6);
    load_layer(eng->local[1], ptrs + 18);
    load_layer(eng->global, ptrs + 30);

    copy_vec(eng->action_kind_w, ptrs[42], N_KINDS * D);
    copy_vec(eng->resources_w, ptrs[43], N_RES * D);
    copy_vec(eng->second_res_w, ptrs[44], N_RES * D);
    copy_vec(eng->card_w, ptrs[45], N_CARDS * D);
    copy_vec(eng->bundle_w, ptrs[46], D * N_BUNDLE);

    // Split policy.0.weight (64, 128) into W_act (64, 64) and W_ctx (64, 64)
    const float* p0w = ptrs[47];
    eng->policy0_w_act.resize(D * D);
    eng->policy0_w_ctx.resize(D * D);
    for (int r = 0; r < D; ++r) {
        std::memcpy(eng->policy0_w_act.data() + r * D, p0w + r * (2 * D), sizeof(float) * D);
        std::memcpy(eng->policy0_w_ctx.data() + r * D, p0w + r * (2 * D) + D, sizeof(float) * D);
    }
    copy_vec(eng->policy0_b, ptrs[48], D);
    copy_vec(eng->policy2_w, ptrs[49], N_HEADS_OUT * D);
    copy_vec(eng->policy2_b, ptrs[50], N_HEADS_OUT);

    eng->init_scratch();
    return eng;
}

void u158_accel_destroy(U158AccelEngine* eng) {
    delete eng;
}

void u158_accel_clear_cache(U158AccelEngine* eng) {
    if (!eng) return;
    eng->cache_valid = false;
    std::memset(eng->cached_token_valid, 0, sizeof(eng->cached_token_valid));
}

void u158_accel_cache_stats(const U158AccelEngine* eng, uint64_t* hits, uint64_t* misses) {
    if (!eng) return;
    if (hits) *hits = eng->cache_hits;
    if (misses) *misses = eng->cache_misses;
}

int u158_accel_policy_log_probs(U158AccelEngine* eng,
                                const float* graph_150x35,
                                const int32_t* hist_48,
                                int n_actions,
                                const int32_t* actions_nx16,
                                float* out_log_probs) {
    if (!eng || !graph_150x35 || !hist_48 || !actions_nx16 || !out_log_probs) return -1;
    return eng->policy_log_probs(graph_150x35, hist_48, n_actions, actions_nx16, out_log_probs);
}

int u158_accel_encode_all(U158AccelEngine* eng,
                          const float* graph_150x35,
                          const int32_t* hist_48,
                          float* out_tokens_150x64) {
    if (!eng || !graph_150x35 || !hist_48 || !out_tokens_150x64) return -1;
    return eng->encode_all(graph_150x35, hist_48, out_tokens_150x64);
}

}  // extern "C"
