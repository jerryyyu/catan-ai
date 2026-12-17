// Offline, finite float32 batch-one inputs from the pinned GoodSettler trace.
// Preserve the two different exponential implementations in torch 2.5.1.
#include <arm_neon.h>
#include <math.h>

typedef float32x4_t V;
extern V Sleef_expf4_u10(V);  // from the verified libtorch_cpu

void gs_softmax(const float *x, float *y) {
    // Six heads, 78 queries per head. Each row has 78 keys.
    for (int r = 0; r < 6 * 78; ++r, x += 78, y += 78) {
        V m = vld1q_f32(x);
        for (int i = 4; i < 76; i += 4) m = vmaxq_f32(m, vld1q_f32(x + i));
        // Overlap the last two keys only for the maximum.
        float mx = vmaxvq_f32(vmaxq_f32(m, vld1q_f32(x + 74)));
        V a = {0}, b = {0};
        for (int i = 0; i < 72; i += 8) {
            V lo = Sleef_expf4_u10(vld1q_f32(x + i) - mx);
            V hi = Sleef_expf4_u10(vld1q_f32(x + i + 4) - mx);
            vst1q_f32(y + i, lo);
            vst1q_f32(y + i + 4, hi);
            a += lo;
            b += hi;
        }
        V lo = Sleef_expf4_u10(vld1q_f32(x + 72) - mx);
        V hi = Sleef_expf4_u10(vcombine_f32(vld1_f32(x + 76), vdup_n_f32(mx)) - mx);
        vst1q_f32(y + 72, lo);
        vst1_f32(y + 76, vget_low_f32(hi));
        a += lo;
        b += vcombine_f32(vget_low_f32(hi), vdup_n_f32(0));
        // Preserve the eight-lane reduction tree, including the partial vector.
        V s = a + b;
        float inv = 1.f / ((s[0] + s[2]) + (s[1] + s[3]));
        for (int i = 0; i < 78; ++i) y[i] *= inv;
    }
}

void gs_gelu(const float *restrict x, float *restrict y) {
    // Separate scalar expf calls from the NEON erf polynomial so the compiler
    // can schedule independent vectors together. Keep the ATen rounding points.
    // The pinned 78 x 768 input divides evenly into 64-element blocks.
    enum { block = 64 };
    _Static_assert((78 * 768) % block == 0, "incomplete GELU block");
    for (int base = 0; base < 78 * 768; base += block) {
        float buf[block];
        for (int i = base; i < base + block; i += 4) {
            V z = vld1q_f32(x + i) * 0.7071067811865475244f;
            vst1q_f32(buf + (i - base), -(z * z));
        }
        for (int j = 0; j < block; ++j) buf[j] = expf(buf[j]);
        for (int i = base; i < base + block; i += 4) {
            V ex = vld1q_f32(buf + (i - base));
            V v = vld1q_f32(x + i), z = v * 0.7071067811865475244f;
            V t = vdupq_n_f32(1.f) / vfmaq_n_f32(vdupq_n_f32(1.f), vabsq_f32(z), .3275911f);
            V p = vfmaq_n_f32(vdupq_n_f32(-1.453152027f), t, 1.061405429f);
            p = vfmaq_f32(vdupq_n_f32(1.421413741f), t, p);
            p = vfmaq_f32(vdupq_n_f32(-.284496736f), t, p);
            p = vfmaq_f32(vdupq_n_f32(.254829592f), t, p);
            V e = vfmsq_f32(vdupq_n_f32(1.f), t * ex, p);
            uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(0x80000000));
            V f = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(e), sign));
            vst1q_f32(y + i, (.5f * v) * (1.f + f));
        }
    }
}
