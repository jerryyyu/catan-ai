// Race clock: expected dice rolls until a seat can afford each build, and until it could reach ten points by always taking the
// build that brings points fastest (five builds are planned, the rest follow at the same pace). A coarse plan, used only as network input: it states what each seat's income, hand, trade
// rates, open spots, road and army races add up to.
#pragma once
#include <arm_neon.h>
#include "game.h"
struct Clock { float eta[4], win; };
// First t with sum over cards of x > 0 ? x / rate : x at least 0, x = have + income * t - cost. Concave in t, so Newton from the left never overshoots.
inline float etaOf(const float* h, const float* in, const float* rt, const float* c) {
  float t = 0; for (int it = 0; it < 6; it++) { float f = 0, s = 0; for (int r = 0; r < 5; r++) { float x = h[r] + in[r] * t - c[r]; bool p = x > 0; f += p ? x * rt[r] : x; s += p ? in[r] * rt[r] : in[r]; } if (f >= -1e-4f) return t; if (s < 1e-4f) return 150; t -= f / s; if (t > 150) return 150; } return t; }
// The same for four costs at once; cost[r] holds card r of each.
inline void eta4(const float* h, const float* in, const float* rt, const float32x4_t cost[5], float out[4]) {
  float32x4_t t = vdupq_n_f32(0), zero = t; const float32x4_t cap = vdupq_n_f32(150), eps = vdupq_n_f32(-1e-4f), tiny = vdupq_n_f32(1e-4f); float32x4_t x0[5]; for (int r = 0; r < 5; r++) x0[r] = vsubq_f32(vdupq_n_f32(h[r]), cost[r]);
  for (int it = 0; it < 5; it++) { float32x4_t f = zero, s = zero;
    for (int r = 0; r < 5; r++) { float32x4_t x = vfmaq_n_f32(x0[r], t, in[r]); float32x4_t w = vbslq_f32(vcgtq_f32(x, zero), vdupq_n_f32(rt[r]), vdupq_n_f32(1)); f = vfmaq_f32(f, x, w); s = vfmaq_n_f32(s, w, in[r]); }
    uint32x4_t go = vandq_u32(vcltq_f32(f, eps), vcltq_f32(t, cap)); if (!vmaxvq_u32(go)) break;
    float32x4_t n = vminq_f32(vsubq_f32(t, vdivq_f32(f, vmaxq_f32(s, tiny))), cap); n = vbslq_f32(vcltq_f32(s, tiny), cap, n); t = vbslq_f32(go, n, t); }
  vst1q_f32(out, t); }
inline void spend(float* h, const float* in, const float* rt, const float* c, float t) { float D = 0, S = 0; for (int r = 0; r < 5; r++) { h[r] += in[r] * t - c[r]; if (h[r] < 0) D -= h[r], h[r] = 0; else S += h[r] * rt[r]; } float k = S > 1e-6f ? std::max(0.f, 1 - D / S) : 0; if (D > 0) for (int r = 0; r < 5; r++) h[r] *= k; }
inline Clock clockOf(const Board& b, const View& w, int p) {
  const Geo& g = w.geo[p]; float in[5] = {}, h[5], rt[5]; static const float pp[10] = {1, 2, 3, 4, 5, 5, 4, 3, 2, 1};
  for (int r = 0; r < 5; r++) { for (int k = 0; k < 10; k++) in[r] += g.cnt[r * 10 + k] * pp[k]; h[r] = w.h[p][r]; rt[r] = g.port >> r & 1 ? .5f : g.port >> 5 & 1 ? 1 / 3.f : .25f; }
  int rr = b.res[w.robber]; if (rr != DESERT) in[rr] -= .7f * pips(b.num[w.robber]) * (__builtin_popcountll(w.sett[p] & T.hexV[w.robber]) + 2 * __builtin_popcountll(w.city[p] & T.hexV[w.robber]));
  for (float& x : in) x = std::max(0.f, x) / 36; Clock c; static const float C[4][5] = {{1, 1, 0, 0, 0}, {1, 1, 1, 1, 0}, {0, 0, 0, 2, 3}, {0, 0, 1, 1, 1}}; { float32x4_t cv[5]; for (int r = 0; r < 5; r++) { float q[4] = {C[0][r], C[1][r], C[2][r], C[3][r]}; cv[r] = vld1q_f32(q); } eta4(h, in, rt, cv, c.eta); }
  float un = 0; for (float u : w.unseen) un += u; float vp = p == w.me ? w.vp() : w.publicVP(p) + (un > 0 ? (w.devOld[p] + w.devNew[p]) * w.unseen[VPCARD] / un : 0), need = 10 - vp, tot = 0; int ns = __builtin_popcountll(w.sett[p]), nc = __builtin_popcountll(w.city[p]), nr = w.nroads(p), deck = w.deckLeft, len = w.rlen[p], other = 4, army = 2; bool lr = w.lr == p, la = w.la == p;
  for (int q = 0; q < 4; q++) if (q != p) other = std::max<int>(other, w.rlen[q]), army = std::max<int>(army, w.knights[q]); float kn = w.knights[p] + (p == w.me ? w.dOld[KNIGHT] + w.dNew[KNIGHT] : (w.devOld[p] + w.devNew[p]) * .5f);
  u64 left = w.sett[p]; int used = 0; float pv = un > 0 ? w.unseen[VPCARD] / un : 0, pk = un > 0 ? w.unseen[KNIGHT] / un : 0;
  float pace = 40; for (int step = 0; step < 5 && need > .01f; step++) {
    // Four options: upgrade the best settlement, the nearest open spot, a development card, roads for the longest road.
    float cs[4][5] = {}, val[4] = {}, gain[4] = {}, tm[4]; int up = -1, bd = 0; for (auto& q : cs) q[0] = 1e6f;
    if (ns > 0 && nc < 4) { int bp = -1; FORBITS(v, left) if (b.vtot[v] > bp) bp = b.vtot[v], up = v; memcpy(cs[0], C[2], 20); val[0] = 1; gain[0] = std::max(0, bp); }
    if (ns < 5) for (int d = 0; d < LEVELS; d++) if (!(used >> d & 1) && g.spot[d][0] > 0 && nr + d <= 15) { float q[5] = {1.f + d, 1.f + d, 1, 1, 0}; memcpy(cs[1], q, 20); for (int r = 0; r < 5; r++) gain[1] += g.spot[d][3 + r] * 5; val[1] = g.spot[d][10] > 0 && d ? .8f : 1.f; bd = d; break; }
    if (deck > 0) { val[2] = pv; if (!la && kn < army + 1) val[2] += 2 * pk / (army + 1 - kn + .5f) * .8f; memcpy(cs[2], C[3], 20); }
    if (!lr && other + 1 - len <= 4 && nr + other + 1 - len <= 15) { float k = other + 1 - len; cs[3][0] = cs[3][1] = k; val[3] = 1.6f; }
    float32x4_t cv[5]; for (int r = 0; r < 5; r++) { float q[4] = {cs[0][r], cs[1][r], cs[2][r], cs[3][r]}; cv[r] = vld1q_f32(q); } eta4(h, in, rt, cv, tm);
    float bs = 0, bt = 0, bv = 0; int bk = -1; float cost[5] = {}; for (int k = 0; k < 4; k++) if (val[k] > 0 && tm[k] < 150) { float q = (val[k] + gain[k] * .012f * need) / (tm[k] + 3); if (q > bs) bs = q, bt = tm[k], bv = val[k], bk = k; } if (bk >= 0) memcpy(cost, cs[bk], 20);
    if (bk < 0 || bt >= 150) { tot += 40 * need; need = 0; break; }
    spend(h, in, rt, cost, bt); tot += bt; need -= bv; pace = step ? .5f * pace + .5f * (bt + 1) / bv : (bt + 1) / bv;
    if (bk == 0) { if (up >= 0) { left &= ~(1ull << up); for (int r = 0; r < 5; r++) in[r] += b.vp[up][r] / 36.f; } ns--; nc++; } else if (bk == 1) { used |= 1 << bd; ns++; nr += bd; len += bd ? 1 : 0; for (int r = 0; r < 5; r++) in[r] += g.spot[bd][3 + r] * 5 / 36; } else if (bk == 2) deck--, kn += pk; else lr = true; }
  c.win = std::min(400.f, tot + (need > .01f ? std::min(40.f, .85f * pace) * need : 0)); return c; }
