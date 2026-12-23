// Rules. Chance results (dice total, stolen card, drawn card) are arguments, so the same code serves self-play,
// rollouts and move-for-move replay against engine.py. Hidden cards live only in State; decisions see a View.
#pragma once
#include "topo.h"

enum Phase : uint8_t { SETUP_S, SETUP_R, ROLL, MAIN, DISCARD, ROBBER, STEAL, FREE_ROAD, OVER };
enum ActT : uint8_t { A_ROLL, A_END, A_ROAD, A_SETT, A_CITY, A_BUYDEV, A_KNIGHT, A_RB, A_YOP, A_MONO, A_BANK, A_ROBBER, A_STEAL, A_DISCARD };
struct Act { uint8_t t = 0, a = 0, b = 0, c = 0; bool operator==(const Act& o) const { return t == o.t && a == o.a && b == o.b && c == o.c; } };

constexpr int LEVELS = 4, SPOT = 11;
struct Geo { uint8_t cnt[50]; uint8_t port; float spot[LEVELS][SPOT]; };  // derived board facts for one seat

// What one seat can work out about every hand from public events: expected counts, consistent with hand sizes and bank.
struct Track {
  float e[4][5]; bool dirty;
  void clear() { memset(this, 0, sizeof *this); }
  void add(int p, int r, float n) { e[p][r] += n; if (e[p][r] < -1e-3f) dirty = true; }
  void steal(int me, int thief, int victim, int res, int victimSize) {  // res < 0: unseen by this viewer
    if (res >= 0) { add(victim, res, -1); add(thief, res, 1); return; }
    float k = 1.f / std::max(1, victimSize);
    for (int r = 0; r < 5; r++) { float q = e[victim][r] * k; e[victim][r] -= q; e[thief][r] += q; }
  }
  // Restore exact margins (hand sizes, cards outside the bank) after an event contradicted the expectation.
  void fix(int me, const uint8_t size[4], const uint8_t bank[5], const int own[5]) {
    float col[5]; for (int r = 0; r < 5; r++) { e[me][r] = own[r]; col[r] = 19 - bank[r] - own[r]; }
    for (int p = 0; p < 4; p++) if (p != me) for (int r = 0; r < 5; r++) e[p][r] = col[r] > 0 && size[p] ? std::max(e[p][r], 0.f) + 1e-3f : 0.f;
    for (int it = 0; it < 200; it++) {
      if (it % 8 == 7) { float bad = 0; for (int r = 0; r < 5; r++) { float s = 0; for (int p = 0; p < 4; p++) if (p != me) s += e[p][r]; bad = std::max(bad, std::fabs(s - col[r])); } if (bad < .02f) break; }
      for (int r = 0; r < 5; r++) { float s = 0; for (int p = 0; p < 4; p++) if (p != me) s += e[p][r]; if (s > 0) for (int p = 0; p < 4; p++) if (p != me) e[p][r] *= col[r] / s; }
      for (int p = 0; p < 4; p++) if (p != me) { float s = 0; for (int r = 0; r < 5; r++) s += e[p][r]; if (s > 0) for (int r = 0; r < 5; r++) e[p][r] *= size[p] / s; }
    }
    dirty = false;
  }
};

struct Pub {  // everything public
  u128 roads[4], allRoads; u64 sett[4], city[4], occ, blocked;
  uint8_t bank[5], hsize[4], devOld[4], devNew[4], knights[4], played[5], deckLeft, rlen[4];
  int8_t lr, la, pendV, winner; uint8_t robber, phase, cur, ret, setupIdx, freeRoads, devPlayed, disc[4]; uint16_t turn;
  Geo geo[4];
  uint16_t vcode[NV];  // per vertex: owner state (4 bits) and every seat's distance in roads, 0..3 or 4 = far (3 bits each)
  int publicVP(int p) const { return __builtin_popcountll(sett[p]) + 2 * __builtin_popcountll(city[p]) + 2 * (lr == p) + 2 * (la == p); }
  int nroads(int p) const { return __builtin_popcountll(u64(roads[p])) + __builtin_popcountll(u64(roads[p] >> 64)); }
  u64 build(int p) const { return sett[p] | city[p]; }
  void init(const Board& b) { memset((void*)this, 0, sizeof *this); for (auto& x : bank) x = 19; deckLeft = 25; lr = la = pendV = winner = -1; robber = b.desert; phase = SETUP_S; ret = MAIN; }
  int rate(const Board& b, int p, int r) const { u64 m = build(p); return m & b.portMask[r] ? 2 : m & b.portMask[5] ? 3 : 4; }
  u64 roadEnds(int p) const { u64 m = 0; for (u128 r = roads[p]; r;) { int e = u64(r) ? __builtin_ctzll(u64(r)) : 64 + __builtin_ctzll(u64(r >> 64)); r &= r - 1; m |= 1ull << T.ev[e][0] | 1ull << T.ev[e][1]; } return m; }
  u64 legalSett(int p, bool setup) const { if (__builtin_popcountll(sett[p]) >= 5) return 0; u64 all = (1ull << NV) - 1; return (setup ? all : roadEnds(p)) & ~blocked; }
  u128 legalRoads(int p) const {
    if (nroads(p) >= 15) return 0;
    u64 conn = (build(p) | roadEnds(p)) & ~(occ & ~build(p)); u128 c = 0; FORBITS(v, conn) c |= T.vEdges[v]; return c & ~allRoads; }
  uint8_t victims(int p, int tile) const { uint8_t m = 0; for (int q = 0; q < 4; q++) if (q != p && hsize[q] && (build(q) & T.hexV[tile])) m |= 1 << q; return m; }

  // Cards every seat receives on a roll of d, with the bank-shortage rule.
  bool produce(const Board& b, int d, int got[4][5]) const {
    int cl[5][4] = {}; bool any = false; memset(got, 0, sizeof(int) * 20);
    for (int i = 0; i < b.nBy[d]; i++) { int h = b.by[d][i]; if (h == robber) continue; for (int p = 0; p < 4; p++) cl[b.res[h]][p] += __builtin_popcountll(sett[p] & T.hexV[h]) + 2 * __builtin_popcountll(city[p] & T.hexV[h]); }
    for (int r = 0; r < 5; r++) { int tot = 0, n = 0, who = -1; for (int p = 0; p < 4; p++) if (cl[r][p]) tot += cl[r][p], n++, who = p; if (!tot) continue;
      if (tot <= bank[r]) { for (int p = 0; p < 4; p++) got[p][r] = cl[r][p]; any = true; } else if (n == 1 && bank[r]) got[who][r] = bank[r], any = true; }
    return any; }
  static int walk(u128 own, u64 stop, int v, u128 used) {
    int best = 0;
    for (int k = 0; k < T.vdeg[v]; k++) { int e = T.ve[v][k]; u128 b = u128(1) << e; if (!(own & b) || (used & b)) continue;
      int w = T.vn[v][k], len = 1 + (stop >> w & 1 ? 0 : walk(own, stop, w, used | b)); if (len > best) best = len; }
    return best; }
  int longest(int p) const { int n = nroads(p), best = 0; if (n <= 1) return n; u64 stop = occ & ~build(p), ends = roadEnds(p);
    FORBITS(v, ends) { best = std::max(best, walk(roads[p], stop, v, 0)); if (best == n) break; } return best; }
  void award() { int mx = 0; for (int x : rlen) mx = std::max(mx, x); int8_t h = -1; if (mx >= 5) { int n = 0, who = -1; for (int p = 0; p < 4; p++) if (rlen[p] == mx) n++, who = p; h = lr >= 0 && rlen[lr] == mx ? lr : n == 1 ? who : -1; } lr = h; }
  void addRoad(int p, int e) { roads[p] |= u128(1) << e; allRoads |= u128(1) << e; rlen[p] = longest(p); award(); }
  void addSett(int p, int v) { sett[p] |= 1ull << v; occ |= 1ull << v; blocked |= T.adj[v]; bool ch = false;
    for (int q = 0; q < 4; q++) if (q != p) { u128 x = roads[q] & T.vEdges[v]; if (x & (x - 1)) { rlen[q] = longest(q); ch = true; } } if (ch) award(); }
  void addKnight(int p) { knights[p]++; played[KNIGHT]++; int mx = 0; for (int x : knights) mx = std::max(mx, x); if (mx < 3) return; int n = 0, who = -1; for (int q = 0; q < 4; q++) if (knights[q] == mx) n++, who = q; la = la >= 0 && knights[la] == mx ? la : n == 1 ? who : -1; }

  // Production counts, port set and the best open building spots by how many roads away they are, for every seat.
  void calcGeo(const Board& b) {
    u64 lev[4][LEVELS]; float inc[4][5]; uint8_t dist[4][NV]; memset(dist, 4, sizeof dist);
    for (int p = 0; p < 4; p++) { Geo& g = geo[p]; memset(g.cnt, 0, 50); g.port = 0; float* in = inc[p]; for (int r = 0; r < 5; r++) in[r] = 0;
      for (int w = 1; w < 3; w++) FORBITS(v, (w == 1 ? sett : city)[p]) { for (int k = 0; k < T.vhn[v]; k++) { int h = T.vh[v][k]; if (b.num[h]) { g.cnt[b.res[h] * 10 + numIdx(b.num[h])] += w; in[b.res[h]] += w * pips(b.num[h]); } } if (b.port[v] >= 0) g.port |= 1 << b.port[v]; }
      u64 ends = roadEnds(p), enemy = occ & ~build(p), seen = ends | build(p), fr = seen & ~enemy, open = ~blocked & ((1ull << NV) - 1);
      lev[p][0] = ends & open; u128 free = ~allRoads; FORBITS(v, seen) dist[p][v] = 0;
      for (int d = 1; d < LEVELS; d++) { u64 nx = 0; FORBITS(v, fr) for (int k = 0; k < T.vdeg[v]; k++) if (free >> T.ve[v][k] & 1) nx |= 1ull << T.vn[v][k];
        nx &= ~seen; seen |= nx; FORBITS(v, nx) dist[p][v] = d; lev[p][d] = nx & open; fr = nx & ~enemy; } }
    for (int v = 0; v < NV; v++) { int o = blocked >> v & 1; if (occ >> v & 1) for (int p = 0; p < 4; p++) if (build(p) >> v & 1) o = 2 + 2 * p + int(city[p] >> v & 1);
      vcode[v] = o | dist[0][v] << 4 | dist[1][v] << 7 | dist[2][v] << 10 | dist[3][v] << 13; }
    for (int p = 0; p < 4; p++) { float wt[5]; for (int r = 0; r < 5; r++) wt[r] = 4.f / (4.f + inc[p][r]);
      u64 riv = 0;
      for (int d = 0; d < LEVELS; d++) { float* s = geo[p].spot[d]; memset(s, 0, SPOT * 4); for (int q = 0; q < 4; q++) if (q != p) riv |= lev[q][d];
        float b1 = 0, b2 = 0; int top = -1, n = 0;
        FORBITS(v, lev[p][d]) { n++; float x = .1f; for (int r = 0; r < 5; r++) x += b.vp[v][r] * wt[r]; int pt = b.port[v]; if (pt >= 0 && !(geo[p].port >> pt & 1)) x += pt == 5 ? 1.f : std::min(3.f, .25f * (inc[p][pt] + b.vp[v][pt])); if (x > b1) { b2 = b1; b1 = x; top = v; } else if (x > b2) b2 = x; }
        if (top < 0) continue;
        s[0] = std::min(n, 6) / 6.f; s[1] = b1 * .1f; s[2] = b2 * .1f; for (int r = 0; r < 5; r++) s[3 + r] = b.vp[top][r] * .2f;
        int pt = b.port[top]; if (pt == 5) s[8] = 1; else if (pt >= 0) s[9] = (inc[p][pt] + b.vp[top][pt]) * .1f; s[10] = riv >> top & 1; } }
  }
};

struct State : Pub {
  uint8_t pl[4][3];  // monopoly, year of plenty and road building cards each seat has played
  int hand[4][5]; uint8_t dev[4][5], devN[4][5], deck[5]; Track tr[4]; bool noTrack;
  void init(const Board& b) { Pub::init(b); memset(pl, 0, sizeof pl); memset(hand, 0, sizeof hand); memset(dev, 0, sizeof dev); memset(devN, 0, sizeof devN); for (int i = 0; i < 5; i++) deck[i] = DECK[i]; for (auto& t : tr) t.clear(); noTrack = false; calcGeo(b); }
  int vp(int p) const { return publicVP(p) + dev[p][VPCARD] + devN[p][VPCARD]; }
  void settle() { if (!noTrack) for (int v = 0; v < 4; v++) if (tr[v].dirty) tr[v].fix(v, hsize, bank, hand[v]); }
  void move(int p, int r, int n) { hand[p][r] += n; hsize[p] += n; for (auto& t : tr) t.add(p, r, n); }  // public change
  void fromBank(int p, int r, int n) { bank[r] -= n; move(p, r, n); }
  void pay(int p, int what) { for (int r = 0; r < 5; r++) if (COST[what][r]) fromBank(p, r, -COST[what][r]); }
  bool can(int p, int what) const { for (int r = 0; r < 5; r++) if (hand[p][r] < COST[what][r]) return false; return true; }
  void check() { if (phase > SETUP_R && phase != OVER && vp(cur) >= 10) { winner = cur; phase = OVER; } }

  void roll(const Board& b, int d) {
    if (d == 7) { bool any = false; for (int p = 0; p < 4; p++) { disc[p] = hsize[p] > 7 ? hsize[p] / 2 : 0; any |= disc[p] > 0; } ret = MAIN; phase = any ? DISCARD : ROBBER; check(); return; }
    int got[4][5]; produce(b, d, got); for (int p = 0; p < 4; p++) for (int r = 0; r < 5; r++) if (got[p][r]) fromBank(p, r, got[p][r]);
    phase = MAIN; check(); }
  void steal(int victim, int r) { hand[victim][r]--; hand[cur][r]++; int sz = hsize[victim]; hsize[victim]--; hsize[cur]++;
    if (!noTrack) for (int v = 0; v < 4; v++) tr[v].steal(v, cur, victim, v == cur || v == victim ? r : -1, sz); phase = ret; settle(); check(); }
  void trade(int p, int q, const int give[5], const int get[5]) { for (int r = 0; r < 5; r++) { int n = get[r] - give[r]; if (n) { move(p, r, n); move(q, r, -n); } } settle(); check(); }
  int sampleCard(int p, Rng& g) const { int k = g.below(hsize[p]); for (int r = 0; r < 5; r++) if ((k -= hand[p][r]) < 0) return r; return 4; }
  int sampleDev(Rng& g) const { int k = g.below(deckLeft); for (int t = 0; t < 5; t++) if ((k -= deck[t]) < 0) return t; return 0; }

  // One engine-level action by seat p. ``chance``: dice total, stolen resource or drawn card where one is needed.
  void apply(const Board& b, int p, Act x, int chance = 0) {
    switch (x.t) {
      case A_ROLL: roll(b, chance); settle(); return;
      case A_END: for (int t = 0; t < 5; t++) dev[p][t] += devN[p][t], devN[p][t] = 0; devOld[p] += devNew[p]; devNew[p] = 0; devPlayed = 0; cur = (cur + 1) & 3; phase = ROLL; turn++; break;
      case A_ROAD: if (phase == MAIN) pay(p, 0); addRoad(p, x.a);
        if (phase == SETUP_R) { static const int ord[9] = {0,1,2,3,3,2,1,0,0}; pendV = -1; cur = ord[++setupIdx]; phase = setupIdx == 8 ? ROLL : SETUP_S; }
        else if (phase == FREE_ROAD && (!--freeRoads || !legalRoads(p))) { freeRoads = 0; phase = ret; }
        calcGeo(b); break;
      case A_SETT: if (phase == MAIN) pay(p, 1); addSett(p, x.a);
        if (phase == SETUP_S) { pendV = x.a; if (setupIdx >= 4) for (int k = 0; k < T.vhn[x.a]; k++) { int r = b.res[T.vh[x.a][k]]; if (r != DESERT && bank[r]) fromBank(p, r, 1); } phase = SETUP_R; }
        calcGeo(b); break;
      case A_CITY: pay(p, 2); sett[p] &= ~(1ull << x.a); city[p] |= 1ull << x.a; calcGeo(b); break;
      case A_BUYDEV: pay(p, 3); deck[chance]--; deckLeft--; devN[p][chance]++; devNew[p]++; break;
      case A_KNIGHT: useDev(p, KNIGHT); addKnight(p); ret = phase; phase = ROBBER; break;
      case A_RB: useDev(p, ROADB); played[ROADB]++; pl[p][2]++; ret = phase; phase = FREE_ROAD; freeRoads = 2; break;
      case A_YOP: useDev(p, YOP); played[YOP]++; pl[p][1]++; fromBank(p, x.a, 1); if (x.b < 5) fromBank(p, x.b, 1); break;
      case A_MONO: useDev(p, MONO); played[MONO]++; pl[p][0]++; for (int q = 0; q < 4; q++) if (q != p) { int n = hand[q][x.a]; if (n) { move(q, x.a, -n); move(p, x.a, n); } } for (auto& t : tr) { for (int q = 0; q < 4; q++) t.e[q][x.a] = q == p ? hand[p][x.a] : 0; t.dirty = true; } break;
      case A_BANK: fromBank(p, x.a, -rate(b, p, x.a)); fromBank(p, x.b, 1); break;
      case A_ROBBER: robber = x.a; phase = victims(p, x.a) ? STEAL : ret; break;
      case A_STEAL: steal(x.a, chance); return;
      case A_DISCARD: fromBank(p, x.a, -1); if (!--disc[p]) { bool any = false; for (int d : disc) any |= d > 0; if (!any) phase = ROBBER; } break;
    }
    settle(); check();
  }
  void useDev(int p, int t) { dev[p][t]--; devOld[p]--; devPlayed = 1; }
};

// The position as one seat may know it: own cards exact, other hands as expected counts, other development cards as counts.
struct View : Pub {
  int me; float h[4][5]; uint8_t dOld[5], dNew[5], commit; float unseen[5];  // commit: chose to roll now
  void from(const State& s, int v) { *(Pub*)this = s; me = v; commit = 0; for (int p = 0; p < 4; p++) for (int r = 0; r < 5; r++) h[p][r] = p == v ? s.hand[v][r] : s.tr[v].e[p][r]; memcpy(dOld, s.dev[v], 5); memcpy(dNew, s.devN[v], 5); seen(); }
  void seen() { for (int t = 0; t < 5; t++) unseen[t] = DECK[t] - played[t] - dOld[t] - dNew[t]; }
  int vp() const { return publicVP(me) + dOld[VPCARD] + dNew[VPCARD]; }
  bool can(int w) const { for (int r = 0; r < 5; r++) if (h[me][r] < COST[w][r] - .01f) return false; return true; }
  void bankMove(int p, int r, int n) { h[p][r] = std::max(0.f, h[p][r] + n); hsize[p] += n; bank[r] -= n; }
  void pay(int w) { for (int r = 0; r < 5; r++) if (COST[w][r]) bankMove(me, r, -COST[w][r]); }
  void steal(int victim, int r, float w = 1) { h[victim][r] = std::max(0.f, h[victim][r] - w); h[me][r] += w; }
  void useDev(int t) { dOld[t]--; devOld[me]--; devPlayed = 1; }
  bool roll(const Board& b, int d) {  // the roll as this seat sees it; false if nobody received a card
    commit = 0; if (d == 7) { bool any = false; for (int p = 0; p < 4; p++) { disc[p] = hsize[p] > 7 ? hsize[p] / 2 : 0; any |= disc[p] > 0; } ret = MAIN; phase = any ? DISCARD : ROBBER; return true; }
    int got[4][5]; bool any = produce(b, d, got); if (any) for (int p = 0; p < 4; p++) for (int r = 0; r < 5; r++) if (got[p][r]) bankMove(p, r, got[p][r]); phase = MAIN; return any; }
};

// Legal engine-level actions of seat p from public facts and its own cards. Used by the policy (View) and the replay check.
template <class H> int legal(const Board& b, const Pub& s, int p, const H* hand, const uint8_t* devOld, Act* o) {
  int n = 0; auto add = [&](int t, int a = 0, int c = 0) { o[n].t = t; o[n].a = a; o[n].b = c; o[n].c = 0; n++; };
  auto can = [&](int w) { for (int r = 0; r < 5; r++) if (hand[r] < COST[w][r]) return false; return true; };
  auto roads = [&] { u128 m = s.legalRoads(p); while (m) { int e = u64(m) ? __builtin_ctzll(u64(m)) : 64 + __builtin_ctzll(u64(m >> 64)); m &= m - 1; add(A_ROAD, e); } };
  auto devs = [&] { if (s.devPlayed) return; if (devOld[KNIGHT]) add(A_KNIGHT); if (devOld[MONO]) for (int r = 0; r < 5; r++) add(A_MONO, r); if (devOld[ROADB] && s.legalRoads(p)) add(A_RB);
    if (devOld[YOP]) { int tot = 0; for (int r = 0; r < 5; r++) { tot += s.bank[r]; for (int q = r; q < 5; q++) if (s.bank[r] >= 1 + (r == q) && s.bank[q] >= 1) add(A_YOP, r, q); } if (tot == 1) for (int r = 0; r < 5; r++) if (s.bank[r]) add(A_YOP, r, 5); } };
  switch (s.phase) {
    case SETUP_S: FORBITS(v, s.legalSett(p, true)) add(A_SETT, v); break;
    case SETUP_R: for (int k = 0; k < T.vdeg[s.pendV]; k++) if (!(s.allRoads >> T.ve[s.pendV][k] & 1)) add(A_ROAD, T.ve[s.pendV][k]); break;
    case ROLL: add(A_ROLL); devs(); break;
    case FREE_ROAD: roads(); break;
    case DISCARD: for (int r = 0; r < 5; r++) if (hand[r] > 0) add(A_DISCARD, r); break;
    case ROBBER: for (int t = 0; t < NH; t++) if (t != s.robber) add(A_ROBBER, t); break;
    case STEAL: for (int q = 0, m = s.victims(p, s.robber); q < 4; q++) if (m >> q & 1) add(A_STEAL, q); break;
    case MAIN: add(A_END); devs(); if (s.deckLeft && can(3)) add(A_BUYDEV); if (can(0)) roads();
      if (can(1)) FORBITS(v, s.legalSett(p, false)) add(A_SETT, v);
      if (can(2) && __builtin_popcountll(s.city[p]) < 4) FORBITS(v, s.sett[p]) add(A_CITY, v);
      for (int g = 0; g < 5; g++) if (hand[g] >= s.rate(b, p, g)) for (int r = 0; r < 5; r++) if (r != g && s.bank[r]) add(A_BANK, g, r);
      break;
    default: break;
  }
  return n;
}
