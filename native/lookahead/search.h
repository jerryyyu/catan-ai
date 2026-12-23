// Play-time lookahead: for the best few moves, deal the unseen cards at random, play on with the fast policy for all four
// seats to the end of my next turn(s) with the same dice for every move, and average the network's value there.
#pragma once
#include "selfplay.h"

// A full position consistent with what the viewer knows. Whole expected cards are certain; the rest are dealt by their odds.
inline void deal(const Board& b, const View& w, State& s, Rng& g) {
  *(Pub*)&s = w; memset(s.hand, 0, sizeof s.hand); memset(s.dev, 0, sizeof s.dev); memset(s.devN, 0, sizeof s.devN); int me = w.me, room[4], left[5]; float f[4][5];
  for (int r = 0; r < 5; r++) { s.hand[me][r] = int(w.h[me][r] + .5f); left[r] = 19 - w.bank[r] - s.hand[me][r]; }
  for (int p = 0; p < 4; p++) if (p != me) { room[p] = w.hsize[p]; for (int r = 0; r < 5; r++) { int k = std::min({int(w.h[p][r] + .05f), room[p], left[r]}); s.hand[p][r] = k; room[p] -= k; left[r] -= k; f[p][r] = std::max(0.f, w.h[p][r] - k) + 1e-4f; } } else room[p] = 0;
  int cards[40], n = 0; for (int r = 0; r < 5; r++) while (left[r]-- > 0 && n < 40) cards[n++] = r; for (int i = n - 1; i > 0; i--) std::swap(cards[i], cards[g.below(i + 1)]);
  for (int i = 0; i < n; i++) { float t = 0; for (int p = 0; p < 4; p++) if (room[p] > 0) t += f[p][cards[i]]; float u = g.uni() * t; int q = -1; for (int p = 0; p < 4; p++) if (room[p] > 0) { q = p; if ((u -= f[p][cards[i]]) < 0) break; } if (q >= 0) s.hand[q][cards[i]]++, room[q]--; }
  memcpy(s.dev[me], w.dOld, 5); memcpy(s.devN[me], w.dNew, 5); int pool[25], m = 0; for (int t = 0; t < 5; t++) for (int k = int(w.unseen[t] + .5f); k-- > 0 && m < 25;) pool[m++] = t; for (int i = m - 1; i > 0; i--) std::swap(pool[i], pool[g.below(i + 1)]);
  for (int p = 0; p < 4; p++) if (p != me) { for (int k = 0; k < w.devOld[p] && m; k++) s.dev[p][pool[--m]]++; for (int k = 0; k < w.devNew[p] && m; k++) s.devN[p][pool[--m]]++; }
  memset(s.deck, 0, 5); s.deckLeft = m; while (m) s.deck[pool[--m]]++;
  // Hand sizes follow the deal (they already match unless the counts were inconsistent). Rollout seats know the dealt cards.
  for (int p = 0; p < 4; p++) { int k = 0; for (int r = 0; r < 5; r++) k += s.hand[p][r]; s.hsize[p] = k; } for (int r = 0; r < 5; r++) { int k = 19; for (int p = 0; p < 4; p++) k -= s.hand[p][r]; s.bank[r] = k; }
  s.noTrack = false; for (auto& t : s.tr) { t.dirty = false; for (int p = 0; p < 4; p++) for (int r = 0; r < 5; r++) t.e[p][r] = s.hand[p][r]; }
}

struct Searcher {
  Table t; big::Eval jd; int rollRounds = 1, rollOffers = 3; long rollouts = 0, decisions = 0, changed = 0;
  // Mean value of each choice for w.me; ``rounds`` offers left this turn.
  int run(const Board& b, const View& w, const Net* net, std::vector<Choice>& cs, int sims, int horizon, int rounds, Rng& g) {
    t.b = b; t.rec = false; int n = cs.size(), me = w.me; std::vector<double> sum(n, 0), sq(n, 0); std::vector<int> live(n); for (int i = 0; i < n; i++) live[i] = i; int done = 0; decisions++;
    for (int p = 0; p < 4; p++) { t.who[p] = Player(); t.who[p].net = net; t.who[p].offerRounds = rollRounds; t.pol[p].likely = true; t.pol[p].b = &t.b; t.pol[p].ev.n = net; t.pol[p].maxOffers = rollOffers; t.pol[p].eps = 0; t.pol[p].ev.reset(); }
    State s0; std::vector<std::vector<float>> v(n);
    while (done < sims && live.size() > 1) {
      int batch = std::min(16, sims - done);
      for (int k = 0; k < batch; k++) { deal(b, w, s0, g); u64 sd = g.next(), so = g.next();
        for (int i : live) { t.s = s0; t.dice = Rng(sd); Rng o(so); t.g = &o; t.out = {}; t.ver++; t.rounds = std::min(rounds, rollRounds); t.stopSeat = me; t.stopEnds = horizon + (w.cur == me && w.phase > SETUP_R && cs[i].a[0].t != A_END); t.stopValue = -1; t.maxTurns = 400; const Choice& c = cs[i]; rollouts++;
          int first = c.a[0].t; if (first == A_ROLL) { t.s.apply(t.b, me, c.a[0], t.dice.dice()); t.ver++; } else t.exec(me, c);
          if (t.s.phase != OVER) t.loop();
          v[i].push_back(t.s.phase == OVER ? float(t.s.winner == me) : t.stopValue < 0 ? .25f : t.stopValue); } }
      done += batch; int best = live[0]; std::vector<double> m(n); for (int i : live) { double x = 0; for (float y : v[i]) x += y; m[i] = x / v[i].size(); if (m[i] > m[best]) best = i; }
      std::vector<int> keep; for (int i : live) { if (i == best) { keep.push_back(i); continue; } double d2 = 0, d = m[best] - m[i]; for (int k = 0; k < done; k++) { double e = v[best][k] - v[i][k] - d; d2 += e * e; } double se = std::sqrt(d2 / std::max(1, done - 1) / done); if (d < 2.5 * se + 1e-9 || done < 16) keep.push_back(i); }
      live = keep; for (int i : live) cs[i].v = m[i]; if (live.size() == 1) return live[0]; }
    int best = live[0]; for (int i : live) if (cs[i].v > cs[best].v) best = i; return best; }

  // Every choice played out the same number of times from the same deals and dice; nets[q] plays seat q. No early stopping: these are labels.
  void measure(const Board& b, const View& w, const Net* const nets[4], const std::vector<Choice>& cs, int sims, int horizon, int rounds, Rng& g, float* mean) {
    t.b = b; t.rec = false; int n = cs.size(), me = w.me; decisions++; for (int i = 0; i < n; i++) mean[i] = 0;
    for (int p = 0; p < 4; p++) { t.who[p] = Player(); t.who[p].net = nets[p]; t.who[p].offerRounds = rollRounds; t.pol[p].likely = true; t.pol[p].b = &t.b; t.pol[p].ev.n = nets[p]; t.pol[p].maxOffers = rollOffers; t.pol[p].eps = 0; t.pol[p].ev.reset(); }
    State s0; for (int k = 0; k < sims; k++) { deal(b, w, s0, g); u64 sd = g.next(), so = g.next(); for (int i = 0; i < n; i++) { const Choice& c = cs[i]; t.s = s0; t.dice = Rng(sd); Rng o(so); t.g = &o; t.out = {}; t.ver++; t.rounds = std::min(rounds, rollRounds); t.stopSeat = me; t.stopEnds = horizon + (w.cur == me && w.phase > SETUP_R && c.a[0].t != A_END); t.stopValue = -1; t.maxTurns = 400; rollouts++;
        if (c.a[0].t == A_ROLL) { t.s.apply(t.b, me, c.a[0], t.dice.dice()); t.ver++; } else t.exec(me, c); if (t.s.phase != OVER) t.loop(); mean[i] += (t.s.phase == OVER ? float(t.s.winner == me) : t.stopValue < 0 ? .25f : t.stopValue) / sims; } } }

  // Seat p must hold these cards (it offered them): swap in cards from the other seats' dealt hands. False if impossible.
  static bool force(State& s, int me, int p, const int give[5]) {
    for (int r = 0; r < 5; r++) while (s.hand[p][r] < give[r]) { int q = -1, x = -1; for (int k = 0; k < 4 && q < 0; k++) if (k != me && k != p && s.hand[k][r] > 0) q = k; for (int k = 0; k < 5; k++) if (s.hand[p][k] > give[k]) x = k; if (q < 0 || x < 0) return false;
      s.hand[q][r]--; s.hand[p][r]++; s.hand[p][x]--; s.hand[q][x]++; }
    for (auto& t : s.tr) for (int a = 0; a < 4; a++) for (int r = 0; r < 5; r++) t.e[a][r] = s.hand[a][r]; return true; }
  // Mean gain of trading (seat p gives, seat q gets) over leaving things as they are, for me = w.me, played on with common dice.
  float tradeGain(const Board& b, const View& w, const Net* net, int p, int q, const int give[5], const int get[5], int sims, int horizon, Rng& g) {
    t.b = b; t.rec = false; for (int k = 0; k < 4; k++) { t.who[k] = Player(); t.who[k].net = net; t.who[k].offerRounds = rollRounds; t.pol[k].likely = true; t.pol[k].b = &t.b; t.pol[k].ev.n = net; t.pol[k].maxOffers = rollOffers; t.pol[k].eps = 0; t.pol[k].ev.reset(); }
    State s0; double sum = 0, sq = 0; int n = 0, me = w.me, other = me == p ? q : p; const int* need = me == p ? get : give; decisions++;
    for (int k = 0; k < sims; k++) { deal(b, w, s0, g); if (!force(s0, me, other, need)) continue; u64 sd = g.next(), so = g.next(); float v[2];
      for (int a = 0; a < 2; a++) { t.s = s0; t.dice = Rng(sd); Rng o(so); t.g = &o; t.out = {}; t.ver++; t.rounds = 0; t.stopSeat = me; t.stopEnds = horizon + (w.cur == me); t.stopValue = -1; t.maxTurns = 400; rollouts++;
        if (a) t.s.trade(p, q, give, get); if (t.s.phase != OVER) t.loop(); v[a] = t.s.phase == OVER ? float(t.s.winner == me) : t.stopValue < 0 ? .25f : t.stopValue; }
      double d = v[1] - v[0]; sum += d; sq += d * d; n++; if (n >= 16 && n % 8 == 0) { double m = sum / n, se = std::sqrt(std::max(0., sq / n - m * m) / n); if (std::fabs(m) > 2.5 * se) break; } }
    return n ? sum / n : 0; }

  // The best move after lookahead over the top few by the network. The returned value stays on the network's scale for trade decisions.
  Choice pick(const Board& b, const View& w, const Net* net, std::vector<Choice> cs, const Choice& c, int sims, int top, int horizon, float gap, int rounds, Rng& g) {
    std::sort(cs.begin(), cs.end(), [](const Choice& x, const Choice& y) { return x.v > y.v; }); size_t k = 1; while (k < cs.size() && k < size_t(top) && cs[k].v > cs[0].v - gap) k++; cs.resize(k);
    if (k < 2 || cs[0].v >= 1) return c; float base = cs[0].v; int i = run(b, w, net, cs, sims, horizon, rounds, g); changed += i != 0; Choice r = cs[i]; r.v = base; return r; }
};

inline Choice Table::searched(const View& w, int p, const Choice& c) {
  if (!look) look = std::make_shared<Searcher>(); const Player& q = who[p]; look->rollRounds = q.rollRounds; look->jd.n = q.leaf; look->t.judge = q.leaf ? &look->jd : nullptr; bool op = w.phase <= SETUP_R;
  return look->pick(b, w, q.net, pol[p].cs, c, op ? q.openSims : q.sims, op ? q.openTop : q.top, op ? q.openHorizon : q.horizon, op ? q.openGap : q.gap, rounds, *g); }

inline float Table::answered(const View& w, int p, int q, const Offer& o) { if (!look) look = std::make_shared<Searcher>(); return look->tradeGain(b, w, who[q].net, p, q, o.give, o.get, who[q].answerSims, who[q].horizon, *g); }
