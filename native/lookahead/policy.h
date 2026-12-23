// Move choice: apply every legal move to the View, score the result, take the best. Decisions read a View only.
#pragma once
#include "net.h"

struct Choice { Act a[3]; int n = 0; float v = -1; bool win = false, chance = false; float e[4]; };  // chance: the result has a random part and e holds every seat's average odds
struct Offer { int give[5], get[5]; float v; };

// The effect of one of my own actions on what I know. Stolen cards enter as an expectation (see decide for exact scoring).
inline void vapply(const Board& b, View& w, Act x) {
  int m = w.me;
  switch (x.t) {
    case A_ROLL: w.commit = 1; break;
    case A_END: for (int t = 0; t < 5; t++) w.dOld[t] += w.dNew[t], w.dNew[t] = 0; w.devOld[m] += w.devNew[m]; w.devNew[m] = 0; w.devPlayed = 0; w.cur = (w.cur + 1) & 3; w.phase = ROLL; w.turn++; break;
    case A_ROAD: if (w.phase == MAIN) w.pay(0); w.addRoad(m, x.a);
      if (w.phase == SETUP_R) { static const int ord[9] = {0,1,2,3,3,2,1,0,0}; w.pendV = -1; w.cur = ord[++w.setupIdx]; w.phase = w.setupIdx == 8 ? ROLL : SETUP_S; }
      else if (w.phase == FREE_ROAD && (!--w.freeRoads || !w.legalRoads(m))) { w.freeRoads = 0; w.phase = w.ret; }
      w.calcGeo(b); break;
    case A_SETT: if (w.phase == MAIN) w.pay(1); w.addSett(m, x.a);
      if (w.phase == SETUP_S) { w.pendV = x.a; if (w.setupIdx >= 4) for (int k = 0; k < T.vhn[x.a]; k++) { int r = b.res[T.vh[x.a][k]]; if (r != DESERT && w.bank[r]) w.bankMove(m, r, 1); } w.phase = SETUP_R; }
      w.calcGeo(b); break;
    case A_CITY: w.pay(2); w.sett[m] &= ~(1ull << x.a); w.city[m] |= 1ull << x.a; w.calcGeo(b); break;
    case A_BUYDEV: w.pay(3); w.deckLeft--; w.devNew[m]++; break;
    case A_KNIGHT: w.useDev(KNIGHT); w.addKnight(m); w.ret = w.phase; w.phase = ROBBER; break;
    case A_RB: w.useDev(ROADB); w.played[ROADB]++; w.ret = w.phase; w.phase = FREE_ROAD; w.freeRoads = 2; break;
    case A_YOP: w.useDev(YOP); w.played[YOP]++; w.bankMove(m, x.a, 1); if (x.b < 5) w.bankMove(m, x.b, 1); break;
    case A_MONO: { w.useDev(MONO); w.played[MONO]++; float all = 19 - w.bank[x.a]; w.hsize[m] += int(std::lround(all - w.h[m][x.a]));
      for (int q = 0; q < 4; q++) if (q != m) { w.hsize[q] -= std::min<int>(w.hsize[q], int(std::lround(w.h[q][x.a]))); w.h[q][x.a] = 0; } w.h[m][x.a] = all; break; }
    case A_BANK: { int k = w.rate(b, m, x.a); w.bankMove(m, x.a, -k); w.bankMove(m, x.b, 1); break; }
    case A_ROBBER: w.robber = x.a; w.phase = w.victims(m, x.a) ? STEAL : w.ret; break;
    case A_STEAL: { float k = 1.f / std::max<int>(1, w.hsize[x.a]); for (int r = 0; r < 5; r++) { float q = w.h[x.a][r] * k; w.h[x.a][r] -= q; w.h[m][r] += q; } w.hsize[x.a]--; w.hsize[m]++; w.phase = w.ret; break; }
    case A_DISCARD: w.bankMove(m, x.a, -1); w.disc[m]--; break;
  }
}
inline bool won(const View& w) { return w.cur == w.me && w.phase > SETUP_R && w.vp() >= 10; }

struct Policy {
  const Board* b; Eval ev; Rng* rng = nullptr; float eps = 0, acceptMargin = .002f, offerMargin = .002f; int maxOffers = 5, screen = 12; bool wide = false, likely = false; int deep = 0;  // wide: consider every robber hex (play time); likely: only offers my own network expects the partner to like
  float score(const View& w) { if (won(w)) { ev.prob[0] = 1; ev.prob[1] = ev.prob[2] = ev.prob[3] = 0; return 1.f; } return ev.eval(*b, w); }

  // Exact value of stealing from seat q in view w (robber already placed): average over the card's odds.
  float stealValue(const View& w, int q, float* e = nullptr) {
    float s[4] = {}, tot = 0; for (int r = 0; r < 5; r++) if (w.h[q][r] > .02f) { View y = w; y.steal(q, r); y.hsize[q]--; y.hsize[w.me]++; y.phase = w.ret; score(y); for (int k = 0; k < 4; k++) s[k] += w.h[q][r] * ev.prob[k]; tot += w.h[q][r]; }
    if (tot <= 0) { score(w); memcpy(s, ev.prob, sizeof s); tot = 1; } if (e) for (int k = 0; k < 4; k++) e[k] = s[k] / tot; return s[0] / tot; }

  // All robber placements (with victim) from view w in phase ROBBER; prefix = moves already chosen (a knight).
  void robber(const View& w, const Choice& pre, std::vector<Choice>& out) {
    size_t from = out.size();
    // Hexes that hurt an opponent and not me; any other hex only if there is none of those.
    u64 mine = w.build(w.me), all = w.occ; auto good = [&](int t) { return t != w.robber && (all & T.hexV[t]) && !(mine & T.hexV[t]); }; int ng = 0; for (int t = 0; t < NH; t++) ng += good(t);
    for (int t = 0; t < NH; t++) if (ng && !wide ? good(t) : t != w.robber) { View y = w; Act m{A_ROBBER, uint8_t(t)}; vapply(*b, y, m); int vic = y.phase == STEAL ? y.victims(w.me, t) : 0;
      if (!vic) { Choice c = pre; c.a[c.n++] = m; c.v = score(y); out.push_back(c); }
      for (int q = 0; q < 4; q++) if (vic >> q & 1) { View z = y; Act s{A_STEAL, uint8_t(q)}; vapply(*b, z, s); Choice c = pre; c.a[c.n++] = m; c.a[c.n++] = s; c.v = score(z); out.push_back(c); } }
    std::sort(out.begin() + from, out.end(), [](const Choice& x, const Choice& y) { return x.v > y.v; });
    size_t keep = wide ? 8 : 4; if (out.size() > from + keep) out.resize(from + keep);
    for (size_t i = from; i < out.size(); i++) { Choice& c = out[i]; if (c.a[c.n - 1].t != A_STEAL) continue; View y = w; vapply(*b, y, c.a[c.n - 2]); c.v = stealValue(y, c.a[c.n - 1].a, c.e); c.chance = true; }
  }

  // Every candidate with its value. The caller has set ev.root to this view.
  void candidates(const View& w, std::vector<Choice>& out) {
    out.clear(); int own[5]; for (int r = 0; r < 5; r++) own[r] = int(w.h[w.me][r] + .5f);
    if (w.phase == ROBBER) { robber(w, Choice(), out); return; }
    Act acts[512]; int n = legal(*b, w, w.me, own, w.dOld, acts);
    for (int i = 0; i < n; i++) { Act x = acts[i]; Choice c; c.a[c.n++] = x; View y = w;
      if (x.t == A_KNIGHT) { vapply(*b, y, x); if (won(y)) { y.phase = ROBBER; c.v = 1; c.a[c.n++] = Act{A_ROBBER, uint8_t(w.robber ? 0 : 1)}; out.push_back(c); } else robber(y, c, out); continue; }
      if (x.t == A_RB) { vapply(*b, y, x); std::vector<Choice> first; roads(y, c, first); 
        if (!first.empty() && first[0].n < 3) { std::sort(first.begin(), first.end(), [](const Choice& p, const Choice& q) { return p.v > q.v; });
          for (size_t k = 0; k < first.size() && k < 4; k++) { View z = y; vapply(*b, z, first[k].a[1]); if (z.phase != FREE_ROAD || first[k].v >= 1) out.push_back(first[k]); else roads(z, first[k], out); } }
        continue; }
      if (x.t == A_BUYDEV) { float un = 0; for (float u : w.unseen) un += u; vapply(*b, y, x); memset(c.e, 0, sizeof c.e); for (int t = 0; t < 5; t++) if (w.unseen[t] > 0) { View z = y; z.dNew[t]++; z.unseen[t]--; score(z); for (int k = 0; k < 4; k++) c.e[k] += w.unseen[t] / un * ev.prob[k]; } c.v = c.e[0]; c.chance = true; }
      else if (x.t == A_STEAL) c.v = stealValue(w, x.a, c.e), c.chance = true;
      else { vapply(*b, y, x); if (x.t == A_YOP || x.t == A_MONO || x.t == A_KNIGHT) y.seen(); c.v = score(y); }
      out.push_back(c); }
  }
  void roads(const View& w, const Choice& pre, std::vector<Choice>& out) { Act a[80]; int n = legal(*b, w, w.me, w.h[w.me], w.dOld, a); for (int i = 0; i < n; i++) { View y = w; vapply(*b, y, a[i]); Choice c = pre; c.a[c.n++] = a[i]; c.v = score(y); out.push_back(c); } }

  // Best value reachable by playing up to d more sure moves (builds, bank trades, cards) this turn before anything random happens.
  float follow(const View& w, int d) {
    int own[5]; for (int r = 0; r < 5; r++) own[r] = int(w.h[w.me][r] + .5f); Act a[512]; int n = legal(*b, w, w.me, own, w.dOld, a); float best = -1;
    for (int i = 0; i < n; i++) { if (a[i].t == A_KNIGHT || a[i].t == A_RB || a[i].t == A_BUYDEV || a[i].t == A_ROLL) continue; View y = w; vapply(*b, y, a[i]); if (a[i].t == A_YOP || a[i].t == A_MONO) y.seen(); float v = score(y); if (d > 1 && a[i].t != A_END && v < 1) v = std::max(v, follow(y, d - 1)); best = std::max(best, v); }
    return best; }
  std::vector<Choice> cs; bool explored = false; float band = .04f;  // explored: the last decision was a deliberate non-best move
  Choice decide(const View& w) {
    candidates(w, cs); if (deep && w.phase == MAIN) for (auto& c : cs) if (c.v < 1 && c.n == 1 && c.a[0].t != A_END && c.a[0].t != A_BUYDEV) { View y = w; vapply(*b, y, c.a[0]); if (y.phase == MAIN) c.v = deep > 9 ? follow(y, deep - 9) : std::max(c.v, follow(y, deep)); }
    int best = 0; for (size_t i = 1; i < cs.size(); i++) if (cs[i].v > cs[best].v) best = i;
    if (eps > 0 && cs.size() > 1 && rng->uni() < eps) { int k = 0, pick = best; for (size_t i = 0; i < cs.size(); i++) if (cs[i].v > cs[best].v - band && rng->below(++k) == 0) pick = i; explored = pick != best; best = pick; } else explored = false;
    return cs[best]; }

  // Discard one card at a time: the least costly loss each time.
  void discard(View w, int n, int out[5]) { memset(out, 0, 20); while (n--) { int bi = -1; float bv = -1; for (int r = 0; r < 5; r++) if (w.h[w.me][r] >= 1) { View y = w; vapply(*b, y, Act{A_DISCARD, uint8_t(r)}); float v = score(y); if (v > bv) bv = v, bi = r; } if (bi < 0) return; vapply(*b, w, Act{A_DISCARD, uint8_t(bi)}); out[bi]++; } }

  static View traded(const View& w, int p, int q, const int give[5], const int get[5]) { View y = w; for (int r = 0; r < 5; r++) { int n = get[r] - give[r]; y.h[p][r] = std::max(0.f, y.h[p][r] + n); y.h[q][r] = std::max(0.f, y.h[q][r] - n); y.hsize[p] += n; y.hsize[q] -= n; } return y; }
  // Offers (1:1, 2:1, 1:2) that raise my value above base, best first. ev.root is my current view.
  void offers(const View& w, float base, std::vector<Offer>& out) {
    out.clear(); static const std::vector<std::pair<std::array<int, 5>, std::array<int, 5>>> shapes = [] {
      std::vector<std::array<int, 5>> one, two; for (int i = 0; i < 5; i++) { std::array<int, 5> a{}; a[i] = 1; one.push_back(a); for (int j = i; j < 5; j++) { auto c = a; c[j]++; two.push_back(c); } }
      std::vector<std::pair<std::array<int, 5>, std::array<int, 5>>> s; auto ok = [](auto& x, auto& y) { for (int r = 0; r < 5; r++) if (x[r] && y[r]) return false; return true; };
      for (auto& x : one) for (auto& y : one) if (ok(x, y)) s.push_back({x, y}); for (auto& x : one) for (auto& y : two) if (ok(x, y)) s.push_back({x, y}), s.push_back({y, x}); return s; }();
    // Screen by the value of one card more or less of each kind, then score the most promising offers exactly.
    float rp[4]; ev.rootValue(); memcpy(rp, ev.prob, sizeof rp); float up[5], dn[5]; for (int r = 0; r < 5; r++) { View y = w; y.h[w.me][r] += 1; y.hsize[w.me]++; up[r] = score(y) - base; dn[r] = -1; if (w.h[w.me][r] >= 1) { y = w; y.h[w.me][r] -= 1; y.hsize[w.me]--; dn[r] = score(y) - base; } }
    struct Cand { float est; int s, q; }; Cand cd[128]; int n = 0;
    for (int k = 0; k < int(shapes.size()); k++) { auto& s = shapes[k]; bool can = true; for (int r = 0; r < 5; r++) can &= w.h[w.me][r] >= s.first[r]; if (!can) continue;
      int q = -1; float bl = .3f; for (int p = 0; p < 4; p++) if (p != w.me) { float l = 1; for (int r = 0; r < 5; r++) if (s.second[r]) l *= std::min(1.f, std::max(0.f, w.h[p][r] / s.second[r])); if (l > bl) bl = l, q = p; }
      if (q < 0) continue; float e = 0; for (int r = 0; r < 5; r++) e += s.first[r] * dn[r] + s.second[r] * up[r]; cd[n++] = {e, k, q}; }
    int m = std::min(n, screen); std::partial_sort(cd, cd + m, cd + n, [](const Cand& x, const Cand& y) { return x.est > y.est; });
    for (int i = 0; i < m; i++) { auto& s = shapes[cd[i].s]; Offer o; memcpy(o.give, s.first.data(), 20); memcpy(o.get, s.second.data(), 20); o.v = score(traded(w, w.me, cd[i].q, o.give, o.get)); int k = (cd[i].q - w.me) & 3; if (o.v > base + offerMargin && !(likely && ev.n && ev.prob[k] < rp[k] - .003f)) out.push_back(o); }
    std::sort(out.begin(), out.end(), [](const Offer& x, const Offer& y) { return x.v > y.v; });
  }
};
