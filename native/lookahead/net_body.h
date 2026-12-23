// Features, network and evaluator for one choice of CLOCK, WIDTH and WIDTH2. Included by net.h, and again inside namespace big by bignet.h.
constexpr int PF = 180, GF = 46, NBASE = 4 * PF + GF + 2, NF = NBASE + (CLOCK == 1 ? 48 : 0), XL = CLOCK == 2 ? 40 : 0, NX = NF + XL;  // XL late inputs skip the first layer (CLOCK 2)   // per-seat block, global block

// Clocks of an earlier view (the root), reused for every seat whose situation is unchanged.
struct ClockCache { bool on = false; View w; Clock c[4]; };
inline void features(const Board& b, const View& w, float* x, ClockCache* cc = nullptr, bool isRoot = false) {
  memset(x, 0, NX * sizeof(float));
  auto th = [](float*& o, float v, int from, int n) { for (int k = 0; k < n; k++) *o++ = std::min(1.f, std::max(0.f, v - from - k)); };
  float un = 0; for (int t = 0; t < 5; t++) un += w.unseen[t];
  int best = 0; for (int p = 0; p < 4; p++) best = std::max(best, int(w.rlen[p]));
  for (int i = 0; i < 4; i++) {
    int p = (w.me + i) & 3; float* o = x + i * PF; const Geo& g = w.geo[p]; float inc[5] = {};
    for (int r = 0; r < 5; r++) for (int k = 0; k < 10; k++) { static const float pp[10] = {1, 2, 3, 4, 5, 5, 4, 3, 2, 1}; int c = g.cnt[r * 10 + k]; *o++ = c * .5f; inc[r] += c * pp[k]; }
    float lost[5] = {}; int rr = b.res[w.robber]; if (rr != DESERT) lost[rr] = pips(b.num[w.robber]) * (__builtin_popcountll(w.sett[p] & T.hexV[w.robber]) + 2 * __builtin_popcountll(w.city[p] & T.hexV[w.robber]));
    float tot = 0; for (int r = 0; r < 5; r++) { *o++ = inc[r] * .1f; tot += inc[r] - lost[r]; }
    for (int r = 0; r < 5; r++) *o++ = lost[r] * .2f;
    *o++ = tot * .03f;
    for (int k = 0; k < 6; k++) *o++ = g.port >> k & 1;
    int ns = __builtin_popcountll(w.sett[p]), nc = __builtin_popcountll(w.city[p]), nr = w.nroads(p), vp = i ? w.publicVP(p) : w.vp();
    th(o, ns, 0, 5); th(o, nc, 0, 4); *o++ = nr / 15.f; *o++ = w.rlen[p] * .1f; *o++ = w.lr == p; *o++ = std::min(3.f, float(best - w.rlen[p])) / 3.f;
    *o++ = w.knights[p] * .2f; *o++ = std::min<int>(w.knights[p], 3) / 3.f; *o++ = w.la == p;
    th(o, vp, 2, 8);
    memcpy(o, g.spot, sizeof g.spot); o += LEVELS * SPOT;
    const float* h = w.h[p]; for (int r = 0; r < 5; r++) th(o, h[r], 0, 5);
    *o++ = w.hsize[p] * .1f; th(o, w.hsize[p], 6, 3);
    for (int k = 0; k < 4; k++) { float d = 0; for (int r = 0; r < 5; r++) d += std::max(0.f, COST[k][r] - h[r]); *o++ = d * .25f; }
    if (!i) { for (int t = 0; t < 5; t++) *o++ = w.dOld[t] * .5f; for (int t = 0; t < 5; t++) *o++ = w.dNew[t] * .5f; }
    else { float n = w.devOld[p] + w.devNew[p]; for (int t = 0; t < 5; t++) *o++ = un > 0 ? n * w.unseen[t] / un * .5f : 0; *o++ = w.devOld[p] * .25f; *o++ = w.devNew[p] * .25f; o += 3; }
  }
  float* o = x + 4 * PF; o[(w.cur - w.me) & 3] = 1; o += 4;
  o[w.phase == DISCARD || w.phase == STEAL ? ROBBER : w.phase] = 1; o += 8;
  if (w.phase <= SETUP_R) o[w.setupIdx] = 1; o += 8;
  *o++ = w.commit; *o++ = w.devPlayed; *o++ = w.freeRoads * .5f; *o++ = w.phase == ROLL || (w.phase > MAIN && w.ret == ROLL);  // still to roll this turn
  for (int r = 0; r < 5; r++) *o++ = w.bank[r] / 19.f; for (int r = 0; r < 5; r++) *o++ = std::max(0, 4 - w.bank[r]) * .25f;
  *o++ = w.deckLeft / 25.f; for (int t = 0; t < 5; t++) *o++ = w.unseen[t] / DECK[t];
  *o++ = std::min<int>(w.turn, 150) / 100.f; for (int i = 0; i < 4; i++) *o++ = w.disc[(w.me + i) & 3] * .2f;
  if (CLOCK) { Clock c[4]; o = x + (CLOCK == 1 ? NBASE : NF); for (int i = 0; i < 4; i++) { int p = (w.me + i) & 3; c[i] = cc && cc->on && sameSeat(cc->w, w, p) ? cc->c[p] : clockOf(b, w, p); for (float t : c[i].eta) *o++ = 6 / (6 + t); *o++ = 12 / (12 + c[i].win); *o++ = std::exp(-c[i].win * .03f); *o++ = std::min(c[i].win, 150.f) / 100; }
    if (cc && isRoot) { for (int i = 0; i < 4; i++) cc->c[(w.me + i) & 3] = c[i]; cc->w = w; cc->on = true; }
    for (float k : {.02f, .05f, .12f}) { float s = 0, e[4]; for (int i = 0; i < 4; i++) s += e[i] = std::exp(-(c[i].win + (i ? 0 : 0)) * k) + 1e-9f; for (int i = 0; i < 4; i++) *o++ = e[i] / s; } }
  if (o - x > NX) { fprintf(stderr, "feature overflow %ld\n", long(o - x)); abort(); }
}

constexpr int H1 = WIDTH, H2 = WIDTH2, H3 = 32, NO = 8;  // outputs: 4 win logits, 4 final points / 10
constexpr int VH = 48, VT = 86;                    // per-vertex units; table rows: 50 (resource, number), 6 ports, 10 owner states, 4 x 5 distances
inline uint16_t relCode(uint16_t c, int me) {      // absolute seats -> seats counted from the viewer
  int o = c & 15; if (o >= 2) o = 2 + 2 * (((o - 2) / 2 - me) & 3) + (o & 1); uint16_t r = o; for (int i = 0; i < 4; i++) r |= (c >> (4 + 3 * ((me + i) & 3)) & 7) << (4 + 3 * i); return r; }
struct Net {
  int dims[5] = {NF, H1, H2, H3, NO}; std::vector<float> w[4], b[4], vt, vp;  // vt: per-vertex tables [VT][VH]; vp: pooled vertices into the first layer [VH][H1]
  static constexpr int in(int l) { return l == 0 ? NF : l == 1 ? H1 + XL : l == 2 ? H2 : H3; }  // width of what layer l reads
  Net() { for (int l = 0; l < 4; l++) w[l].assign(size_t(in(l)) * dims[l + 1], 0), b[l].assign(dims[l + 1], 0); vt.assign(VT * VH, 0); vp.assign(VH * H1, 0); }
  std::vector<std::vector<float>*> params() { return {&w[0], &b[0], &w[1], &b[1], &w[2], &b[2], &w[3], &b[3], &vt, &vp}; }
  static double gauss(Rng& g) { return std::sqrt(-2 * std::log(g.uni() + 1e-12)) * std::cos(2 * M_PI * g.uni()); }
  void initVertex(Rng& g, double out) { for (auto& v : vt) v = .25 * gauss(g); for (auto& v : vp) v = out * gauss(g); }
  void init(Rng& g) { for (int l = 0; l < 4; l++) { double s = std::sqrt((l == 0 ? 1.0 / 60 : 2.0 / dims[l]) * (l == 3 ? .1 : 1)); for (auto& v : w[l]) v = s * gauss(g); } initVertex(g, .1); }
  bool save(const char* f) { std::string tmp = std::string(f) + ".tmp"; FILE* o = fopen(tmp.c_str(), "wb"); if (!o) return false; int hd[2] = {XL ? 0x4A7A0003 : 0x4A7A0002, NF}; fwrite(hd, 4, 2, o); fwrite(dims, 4, 5, o); for (auto* p : params()) fwrite(p->data(), 4, p->size(), o); return fclose(o) == 0 && !rename(tmp.c_str(), f); }
  // Also reads a net without the vertex part, with fewer inputs or with narrower layers: whatever is added starts with no effect on the output.
  bool load(const char* f) { FILE* i = fopen(f, "rb"); if (!i) return false; int hd[2], d[5]; bool ok = fread(hd, 4, 2, i) == 2 && (hd[0] == 0x4A7A0001 || hd[0] == 0x4A7A0002 || (XL && hd[0] == 0x4A7A0003)) && hd[1] <= NF && fread(d, 4, 5, i) == 5 && d[0] == hd[1] && d[1] <= H1 && d[2] <= H2 && !memcmp(d + 3, dims + 3, 8);
    if (!ok) { fclose(i); return false; } Rng g(17); init(g); int h = d[1]; bool old = hd[0] == 0x4A7A0001; initVertex(g, 0); auto rd = [&](float* p, size_t n) { ok = ok && fread(p, 4, n, i) == n; };
    std::fill(w[0].begin() + size_t(d[0]) * H1, w[0].end(), 0); for (int j = 0; j < d[0]; j++) rd(&w[0][size_t(j) * H1], h); rd(b[0].data(), h); int h2 = d[2]; for (int j = 0; j < H1; j++) { float* q = &w[1][size_t(j) * H2]; if (j < h) rd(q, h2); else std::fill(q, q + h2, 0); } std::fill(w[1].begin() + size_t(H1) * H2, w[1].end(), 0); if (hd[0] == 0x4A7A0003) for (int j = 0; j < XL; j++) rd(&w[1][size_t(H1 + j) * H2], h2); rd(b[1].data(), h2); for (int j = h2; j < H2; j++) std::fill(&w[2][size_t(j) * H3], &w[2][size_t(j) * H3] + H3, 0); for (int l = 2; l < 4; l++) if (l == 2) { rd(w[2].data(), size_t(h2) * H3); rd(b[2].data(), H3); } else rd(w[l].data(), w[l].size()), rd(b[l].data(), b[l].size());
    if (!old) { rd(vt.data(), vt.size()); for (int j = 0; j < VH; j++) rd(&vp[size_t(j) * H1], h); } fclose(i); return ok; }
  bool vertex() const { for (float x : vp) if (x != 0) return true; return false; }
  // Fixed part of each vertex on this board, and the units of one vertex.
  void statics(const Board& b, float* S) const { for (int v = 0; v < NV; v++) { float* o = S + v * VH; memset(o, 0, VH * 4); auto add = [&](int r) { const float* t = &vt[r * VH]; for (int k = 0; k < VH; k++) o[k] += t[k]; };
      for (int k = 0; k < T.vhn[v]; k++) { int h = T.vh[v][k]; if (b.num[h]) add(b.res[h] * 10 + numIdx(b.num[h])); } if (b.port[v] >= 0) add(50 + b.port[v]); } }
  void unit(const float* __restrict S, uint16_t c, float* __restrict o) const { const float *__restrict p = &vt[(56 + (c & 15)) * VH], *__restrict q = &vt[(66 + (c >> 4 & 7)) * VH], *__restrict r = &vt[(71 + (c >> 7 & 7)) * VH], *__restrict s = &vt[(76 + (c >> 10 & 7)) * VH], *__restrict t = &vt[(81 + (c >> 13 & 7)) * VH];
    for (int k = 0; k < VH; k++) { float x = S[k] + p[k] + q[k] + r[k] + s[k] + t[k]; o[k] = x > 0 ? x : 0; } }
};
constexpr float VSCALE = .125f;

// Scores Views for one seat. root() does the full first layer once; eval() adds only the inputs that changed.
struct Eval {
  const Net* n = nullptr; alignas(64) float x0[NX], a0[H1 + XL], x[NX], a[H1 + XL]; static_assert(NF % 16 == 0); float out[NO], prob[4]; long evals = 0;
  ClockCache cc; int idx[NF]; float val[NF]; bool vert = false; const Net* seen = nullptr; float S[NV * VH]; uint16_t c0[NV]; int me = 0;
  // y += sum of val[i] * row idx[i] of w (rows of H1), four rows a pass.
  void addRows(float* __restrict y, int n) const {
    const float* w = this->n->w[0].data(); int i = 0;
    for (; i + 4 <= n; i += 4) { const float *a = w + size_t(idx[i]) * H1, *b = w + size_t(idx[i + 1]) * H1, *c = w + size_t(idx[i + 2]) * H1, *d = w + size_t(idx[i + 3]) * H1; float p = val[i], q = val[i + 1], r = val[i + 2], s = val[i + 3];
      for (int k = 0; k < H1; k += 16) for (int u = 0; u < 16; u += 4) { float32x4_t z = vld1q_f32(y + k + u); z = vfmaq_n_f32(z, vld1q_f32(a + k + u), p); z = vfmaq_n_f32(z, vld1q_f32(b + k + u), q); z = vfmaq_n_f32(z, vld1q_f32(c + k + u), r); z = vfmaq_n_f32(z, vld1q_f32(d + k + u), s); vst1q_f32(y + k + u, z); } }
    for (; i < n; i++) { const float* a = w + size_t(idx[i]) * H1; float p = val[i]; for (int k = 0; k < H1; k++) y[k] += p * a[k]; } }
  // Small dense layer on max(x, 0); no branches, outputs stay in registers (two accumulator sets hide the latency).
  template <int I, int O> static void layer(const float* x, const float* w, const float* bias, float* out) {
    static_assert(I % 2 == 0 && O % 4 == 0); constexpr int Q = O / 4; float32x4_t r[Q], s[Q], z = vdupq_n_f32(0); for (int k = 0; k < Q; k++) r[k] = vld1q_f32(bias + 4 * k), s[k] = z;
    for (int j = 0; j < I; j += 2) { float32x2_t v = vmax_f32(vld1_f32(x + j), vdup_n_f32(0)); const float *a = w + j * O, *b = a + O; for (int k = 0; k < Q; k++) { r[k] = vfmaq_lane_f32(r[k], vld1q_f32(a + 4 * k), v, 0); s[k] = vfmaq_lane_f32(s[k], vld1q_f32(b + 4 * k), v, 1); } }
    for (int k = 0; k < Q; k++) vst1q_f32(out + 4 * k, vaddq_f32(r[k], s[k])); }
  // Inputs where x and y differ, checked sixteen at a time.
  int diff(const float* x, const float* y) { int m = 0;
    for (int j = 0; j < NF; j += 16) { uint32x4_t e = vandq_u32(vandq_u32(vceqq_f32(vld1q_f32(x + j), vld1q_f32(y + j)), vceqq_f32(vld1q_f32(x + j + 4), vld1q_f32(y + j + 4))), vandq_u32(vceqq_f32(vld1q_f32(x + j + 8), vld1q_f32(y + j + 8)), vceqq_f32(vld1q_f32(x + j + 12), vld1q_f32(y + j + 12))));
      if (vminvq_u32(e)) continue; for (int k = j; k < j + 16; k++) { idx[m] = k; val[m] = x[k] - y[k]; m += x[k] != y[k]; } }
    return m; }
  int chain = 0;  // roots updated from the previous root since the last full recomputation
  void reset() { chain = 0; }
  // Adds to acc the effect of vertices whose state differs from the root's (delta of the pooled units).
  bool vdelta(const uint16_t* c, float* d) const { bool any = false; float p[VH], q[VH]; for (int v = 0; v < NV; v++) if (c[v] != c0[v]) { if (!any) memset(d, 0, VH * 4); any = true; n->unit(S + v * VH, relCode(c0[v], me), p); n->unit(S + v * VH, relCode(c[v], me), q); for (int k = 0; k < VH; k++) d[k] += (q[k] - p[k]) * VSCALE; } return any; }
  void addPool(float* __restrict y, const float* d) const { for (int j = 0; j < VH; j += 4) { const float *a = &n->vp[j * H1], *b = a + H1, *c = b + H1, *e = c + H1; float p = d[j], q = d[j + 1], r = d[j + 2], s = d[j + 3]; for (int k = 0; k < H1; k++) y[k] += p * a[k] + q * b[k] + r * c[k] + s * e[k]; } }
  void root(const Board& b, const View& w) {
    if (!n) { hv = heuristic(b, w); return; }
    if (!chain) cc.on = false; features(b, w, x, &cc, true); float d[VH];
    if (!chain || chain > 200) { memset(x0, 0, sizeof x0); memcpy(a0, n->b[0].data(), H1 * 4); chain = 0; me = w.me; if (seen != n) seen = n, vert = n->vertex();
      if (vert) { n->statics(b, S); memset(d, 0, sizeof d); float u[VH]; for (int v = 0; v < NV; v++) { n->unit(S + v * VH, relCode(w.vcode[v], me), u); for (int k = 0; k < VH; k++) d[k] += u[k] * VSCALE; } addPool(a0, d); } memcpy(c0, w.vcode, sizeof c0); }
    else if (vert && memcmp(c0, w.vcode, sizeof c0)) { if (vdelta(w.vcode, d)) addPool(a0, d); memcpy(c0, w.vcode, sizeof c0); }
    addRows(a0, diff(x, x0)); memcpy(x0, x, sizeof x0); if (XL) memcpy(a0 + H1, x + NF, XL * 4); chain++; }
  float tail(const float* acc) {
    alignas(64) float h2[H2], h3[H3], o[NO]; layer<H1 + XL, H2>(acc, n->w[1].data(), n->b[1].data(), h2); layer<H2, H3>(h2, n->w[2].data(), n->b[2].data(), h3); layer<H3, NO>(h3, n->w[3].data(), n->b[3].data(), o);
    float m = std::max({o[0], o[1], o[2], o[3]}), s = 0; for (int i = 0; i < 4; i++) s += prob[i] = std::exp(o[i] - m); for (int i = 0; i < 4; i++) prob[i] /= s; memcpy(out, o, sizeof out); evals++; return prob[0]; }
  float hv = 0;
  float rootValue() { if (!n) return hv; memcpy(x, x0, sizeof x); return tail(a0); }
  float eval(const Board& b, const View& w) {  // leaves the scored features in x
    if (!n) return heuristic(b, w);
    features(b, w, x, &cc); memcpy(a, a0, sizeof a); if (XL) memcpy(a + H1, x + NF, XL * 4); addRows(a, diff(x, x0)); if (vert && memcmp(c0, w.vcode, sizeof c0)) { float d[VH]; if (vdelta(w.vcode, d)) addPool(a, d); } return tail(a); }
};

