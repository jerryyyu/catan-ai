// Look-ahead for a turn planner: plays each of a few whole plans on to the end of the planner's next turn, all four seats
// moving with a small fast network, from the same dealt hidden cards and the same dice for every plan.
//
// It receives one seat's own cards, public facts and that seat's expected hands of the others, and nothing else. The end
// positions come back as encoder-v3 rows (scripts/encoding_v3.py), so the planner's own value net judges them.
#include "search.h"

namespace {
constexpr int V0 = 152, E0 = 908, P0 = 1196, G0 = 1304, XV = 1324, XE = 1648, XP = 1720, XG = 1756, W3 = 1797;
struct Look {
  Net net; bool ok = false; Board b; int tile[NH], edge[NE];   // tile/edge: the planner's index -> ours (corners share numbers)
  View w; uint8_t pl[4][3]; Table t;
};
inline double p_any_vp(const double pool[5], int h) { double u = 0; for (int i = 0; i < 5; i++) u += pool[i]; if (pool[0] <= 0) return 0; double none = 1; for (int i = 0; i < h; i++) none *= u - i > 0 ? std::max(0., u - pool[0] - i) / (u - i) : 0; return 1 - none; }

// The encoder-v3 row of seat me at the end of its own turn: what encoding_v3.extend(encode(view, world), context) gives.
void row(const Look& L, const State& s, int me, float* o) {
  memset(o, 0, W3 * sizeof(float)); const Board& b = L.b; static const int dev[5] = {VPCARD, KNIGHT, MONO, YOP, ROADB}; static const double deck[5] = {5, 14, 2, 2, 2};
  for (int i = 0; i < NH; i++) { int h = L.tile[i]; o[8 * i + b.res[h]] = 1; o[8 * i + 6] = pips(b.num[h]) / 5.; o[8 * i + 7] = h == s.robber; }
  double hand[4][5]; for (int k = 0; k < 4; k++) { int p = (me + k) & 3; for (int r = 0; r < 5; r++) hand[k][r] = p == me ? s.hand[me][r] : s.tr[me].e[p][r]; }
  for (int v = 0; v < NV; v++) { float* q = o + V0 + 14 * v; for (int k = 0; k < 4; k++) { int p = (me + k) & 3; q[2 * k] = s.sett[p] >> v & 1; q[2 * k + 1] = s.city[p] >> v & 1; } if (b.port[v] >= 0) q[8 + (b.port[v] == 5 ? 0 : 1 + b.port[v])] = 1; }
  for (int i = 0; i < NE; i++) for (int k = 0; k < 4; k++) o[E0 + 4 * i + k] = s.roads[(me + k) & 3] >> L.edge[i] & 1;
  for (int k = 0; k < 4; k++) { int p = (me + k) & 3; float* q = o + P0 + 27 * k; int ns = __builtin_popcountll(s.sett[p]);
    q[0] = s.publicVP(p) / 10.; q[1] = ns / 5.; q[2] = __builtin_popcountll(s.city[p]) / 4.; q[3] = s.nroads(p) / 15.; q[4] = s.rlen[p] / 15.; q[5] = s.lr == p; q[6] = s.la == p; q[7] = s.knights[p] / 14.; q[8] = (s.devOld[p] + s.devNew[p]) / 25.; q[9] = s.hsize[p] / 19.;
    double inc[5] = {}; for (int c = 1; c < 3; c++) FORBITS(v, (c == 1 ? s.sett : s.city)[p]) for (int j = 0; j < T.vhn[v]; j++) { int h = T.vh[v][j]; if (b.num[h] && h != s.robber) inc[b.res[h]] += c * pips(b.num[h]); }
    bool gen = false; for (int r = 0; r < 5; r++) { int rate = s.rate(b, p, r); q[10 + r] = hand[k][r] / 19.; q[15 + r] = inc[r] / 30.; gen |= rate == 3; q[21 + r] = rate == 2; if (!k) o[G0 + 5 + r] = rate / 4.; } q[20] = gen;
    q[26] = ns >= 5 ? 0 : __builtin_popcountll(s.roadEnds(p) & ~s.blocked & ((1ull << NV) - 1)) / 10.; }
  int own[5], fresh[5], nb = 0; for (int i = 0; i < 5; i++) { fresh[i] = s.devN[me][dev[i]]; own[i] = s.dev[me][dev[i]] + fresh[i]; nb += fresh[i]; o[G0 + i] = own[i]; }
  o[G0 + 10] = std::min<int>(s.turn, 400) / 400.; o[G0 + 11 + me] = 1; for (int r = 0; r < 5; r++) { double e = hand[0][r] + hand[1][r] + hand[2][r] + hand[3][r]; o[G0 + 15 + r] = e < 19 ? (19 - e) / 19 : 0; }
  u64 open = ~s.blocked & ((1ull << NV) - 1), ends = s.roadEnds(me); u128 free = ~s.allRoads;
  for (int v = 0; v < NV; v++) o[XV + 6 * v] = open >> v & 1, o[XV + 6 * v + 1] = (open & ends) >> v & 1;
  for (int k = 0; k < 4; k++) { int p = (me + k) & 3; u64 enemy = s.occ & ~s.build(p), seen = s.roadEnds(p) | s.build(p), fr = seen; for (int v = 0; v < NV; v++) o[XV + 6 * v + 2 + k] = seen >> v & 1 ? 0 : 1;
    for (int d = 1; d < 5; d++) { u64 nx = 0; FORBITS(v, fr & ~enemy) for (int j = 0; j < T.vdeg[v]; j++) if (free >> T.ve[v][j] & 1) nx |= 1ull << T.vn[v][j]; nx &= ~seen; seen |= nx; fr = nx; FORBITS(v, nx) o[XV + 6 * v + 2 + k] = d / 5.; } }
  u64 mine = s.build(me) | (ends & ~(s.occ & ~s.build(me))); for (int i = 0; i < NE; i++) { int e = L.edge[i]; o[XE + i] = (free >> e & 1) && ((mine >> T.ev[e][0] | mine >> T.ev[e][1]) & 1); }
  double pool[5], sum = 0; int kn = 0, held = 0, pt[3] = {}; for (int p = 0; p < 4; p++) { kn += s.knights[p]; held += s.devOld[p] + s.devNew[p]; for (int j = 0; j < 3; j++) pt[j] += s.pl[p][j]; }
  for (int i = 0; i < 5; i++) { pool[i] = std::max(0., deck[i] - own[i] - (i == 1 ? kn : i > 1 ? pt[i - 2] : 0)); sum += pool[i]; o[XG + i] = pool[i] / deck[i]; }
  for (int k = 0; k < 4; k++) { int p = (me + k) & 3, h = s.devOld[p] + s.devNew[p]; float* q = o + XP + 9 * k; for (int j = 0; j < 3; j++) q[j] = s.pl[p][j] / 2.; for (int i = 0; i < 5; i++) q[3 + i] = (k ? (sum > 0 ? h * pool[i] / sum : 0) : own[i]) / deck[i]; q[8] = k ? p_any_vp(pool, h) : own[0] > 0; }
  o[XG + 5] = std::max(0, 25 - held - kn - pt[0] - pt[1] - pt[2]) / 25.; o[XG + 6] = 1; o[XG + 7] = s.devPlayed; o[XG + 8] = nb; for (int i = 1; i < 5; i++) o[XG + 8 + i] = own[i] - fresh[i]; o[XG + 16] = 1; }

// Applies one step of a plan; random cards come from ``cards``. False if it is not legal here.
bool step(const Board& b, State& s, int me, Act x, Rng& cards) {
  if (s.cur != me || s.phase == OVER) return false;
  if (x.t == A_STEAL && (s.phase != STEAL || !(s.victims(me, s.robber) >> x.a & 1))) return s.phase != STEAL;   // nobody left to rob
  Act a[512]; int n = legal(b, s, me, s.hand[me], s.dev[me], a); bool ok = false; for (int i = 0; i < n; i++) ok |= a[i] == x; if (!ok) return false;
  int c = x.t == A_STEAL ? s.sampleCard(x.a, cards) : x.t == A_BUYDEV ? s.sampleDev(cards) : 0; s.apply(b, me, x, c); return true; }
}

extern "C" {
Look* la_new(const char* net) { Look* L = new Look; L->ok = L->net.load(net); if (!L->ok) { delete L; return nullptr; } return L; }
void la_free(Look* L) { delete L; }
void la_topology(int* tiles, int* edges) { for (int h = 0; h < NH; h++) tiles[2 * h] = T.hq[h], tiles[2 * h + 1] = T.hr[h]; for (int e = 0; e < NE; e++) edges[2 * e] = T.ev[e][0], edges[2 * e + 1] = T.ev[e][1]; }
void la_board(Look* L, const uint8_t* res, const uint8_t* num, const int8_t* port, const int* tile, const int* edge) { memcpy(L->b.res, res, NH); memcpy(L->b.num, num, NH); memcpy(L->b.port, port, NV); L->b.finish(); memcpy(L->tile, tile, sizeof L->tile); memcpy(L->edge, edge, sizeof L->edge); }
// i: me phase cur robber devPlayed turn lr la, bank5, hsize4, devOld4, devNew4, knights4, own old5, own new5, played by seat 4x3
// (monopoly, year of plenty, road building). m: per seat settlements, cities, roads low, roads high. h: expected hands 4x5.
int la_view(Look* L, const int* i, const u64* m, const float* h) {
  View& w = L->w; memset((void*)&w, 0, sizeof w); w.winner = w.pendV = -1; w.setupIdx = 8; w.ret = MAIN; w.me = *i++; w.phase = *i++; w.cur = *i++; w.robber = *i++; w.devPlayed = *i++; w.turn = *i++; w.lr = *i++; w.la = *i++;
  for (auto& x : w.bank) x = *i++; for (auto& x : w.hsize) x = *i++; for (auto& x : w.devOld) x = *i++; for (auto& x : w.devNew) x = *i++; for (auto& x : w.knights) x = *i++; for (auto& x : w.dOld) x = *i++; for (auto& x : w.dNew) x = *i++; for (auto& q : L->pl) for (auto& x : q) x = *i++;
  int held = 0, gone = 0; for (int p = 0; p < 4; p++) { w.sett[p] = *m++; w.city[p] = *m++; u64 lo = *m++, hi = *m++; w.roads[p] = u128(hi) << 64 | lo; w.allRoads |= w.roads[p]; w.occ |= w.build(p); held += w.devOld[p] + w.devNew[p]; w.played[KNIGHT] += w.knights[p]; w.played[MONO] += L->pl[p][0]; w.played[YOP] += L->pl[p][1]; w.played[ROADB] += L->pl[p][2]; }
  FORBITS(v, w.occ) w.blocked |= T.adj[v]; for (int x : w.played) gone += x; w.deckLeft = 25 - held - gone; for (int p = 0; p < 4; p++) w.rlen[p] = w.longest(p); memcpy(w.h, h, sizeof w.h); w.seen(); w.calcGeo(L->b); return w.rlen[0] | w.rlen[1] << 8 | w.rlen[2] << 16 | w.rlen[3] << 24; }
// One deal, exactly as the rollouts make it: hands 4x5, held cards 4x5, deck 5, for the tests.
void la_deal(Look* L, u64 seed, int* o) { State s; Rng g(seed); deal(L->b, L->w, s, g); for (auto& q : s.hand) for (int x : q) *o++ = x; for (int p = 0; p < 4; p++) for (int t = 0; t < 5; t++) *o++ = s.dev[p][t] + s.devN[p][t]; for (int x : s.deck) *o++ = x; }
// The position right after a plan, one deal: its row for the seat, and public counts to compare with the planner's engine:
// own hand5, own old5, own new5, sizes4, bank5, lengths4, lr, la, robber, phase, winner, own points. Returns steps applied.
int la_after(Look* L, const int* plan, int n, u64 seed, float* x, int* o, int exact) {
  State s; Rng g(seed), c(seed + 1); deal(L->b, L->w, s, g); memcpy(s.pl, L->pl, sizeof s.pl); if (exact) for (auto& t : s.tr) memcpy(t.e, L->w.h, sizeof t.e); int me = L->w.me, k = 0;
  for (; k < n; k++) if (!step(L->b, s, me, Act{uint8_t(plan[k] >> 16), uint8_t(plan[k] >> 8), uint8_t(plan[k])}, c)) break;
  row(*L, s, me, x); for (int v : s.hand[me]) *o++ = v; for (int v : s.dev[me]) *o++ = v; for (int v : s.devN[me]) *o++ = v; for (int v : s.hsize) *o++ = v; for (int v : s.bank) *o++ = v; for (int v : s.rlen) *o++ = v; *o++ = s.lr; *o++ = s.la; *o++ = s.robber; *o++ = s.phase; *o++ = s.winner; *o++ = s.vp(me); return k; }
// Plays every plan ``sims`` times to the end of my next turn. x [sims][plans][1797]: rows for the judge; done [sims][plans]:
// 1 I won, 0 another seat won, -1 judge x; fast [sims][plans]: the fast network's own value there. The turn limit follows the
// decision's turn, so every playout reaches that end or the game's. Returns plan steps refused, or -1 without an end position.
int la_run(Look* L, const int* plans, const int* len, int n, int sims, int horizon, int rounds, u64 seed, float* x, float* done, float* fast) {
  Table& t = L->t; const View& w = L->w; int me = w.me, bad = 0; t.b = L->b; t.rec = false; Rng g(seed); State s0;
  for (int p = 0; p < 4; p++) { t.who[p] = Player(); t.who[p].net = &L->net; t.who[p].offerRounds = rounds; Policy& q = t.pol[p]; q.likely = true; q.b = &t.b; q.ev.n = &L->net; q.maxOffers = 3; q.eps = 0; q.ev.reset(); }
  for (int k = 0; k < sims; k++) { deal(L->b, w, s0, g); memcpy(s0.pl, L->pl, sizeof s0.pl); u64 sd = g.next(), so = g.next(), sc = g.next(); const int* pl = plans;
    for (int i = 0; i < n; i++, x += W3, done++, fast++) { t.s = s0; t.dice = Rng(sd); Rng o(so), c(sc); t.g = &o; t.out = {}; t.ver++; t.rounds = 0; t.stopSeat = me; t.stopEnds = horizon; t.stopValue = -1; t.maxTurns = w.turn + 4 * horizon + 1; t.haveEnd = false;
      for (int j = 0; j < len[i] && t.s.phase != OVER; j++) bad += !step(t.b, t.s, me, Act{uint8_t(pl[j] >> 16), uint8_t(pl[j] >> 8), uint8_t(pl[j])}, c); pl += len[i];
      if (t.s.phase == MAIN && t.s.cur == me) t.s.apply(t.b, me, Act{A_END}); t.ver++; if (t.s.phase != OVER) t.loop();
      if (t.s.phase == OVER) *done = *fast = t.s.winner == me; else { if (!t.haveEnd) return -1; *done = -1; *fast = t.stopValue; row(*L, t.atEnd, me, x); } } }
  return bad; }
}
