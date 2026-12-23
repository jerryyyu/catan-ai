// One full game between four policies, with an optional record of every seat's chain of positions.
#pragma once
#include <memory>
#include "bignet.h"
#include "policy.h"
typedef __fp16 half;

struct Node { half x[NX]; uint16_t code[NV]; float p[4], e[4]; uint8_t turnEnd, cut, setup, roll; };  // p: every seat's odds here; e: their average before the roll that led here was known (with luckAll also a card drawn or stolen, which is biased: unplayed cards in other hands are mostly points), else equal to p.
                                                     // cut: reached by an exploring move, so earlier positions must not learn from what followed; roll: 1 after my roll, 2 after another seat's
// A move that was not played, with the odds one step further on: teaches the network about its rejected moves.
struct Extra { half x[NX]; uint16_t code[NV]; float y[4]; };
struct GameOut { int winner; int vp[4]; int turns; long decisions, evals, trades, offers; };

struct Player { const Net* net = nullptr; const Net* openNet = nullptr;  // openNet: another network for the opening placements (to tell where a gain comes from)
  bool quiet = false;  // quiet: plays but its positions are not recorded
  float eps = 0; int offerRounds = 2; bool trade = true; int sims = 0, top = 5, horizon = 1; float gap = .04f; int openSims = 0, openTop = 8, openHorizon = 3; float openGap = .1f; int answerSims = 0, rollRounds = 1; const big::Net* leaf = nullptr;  // lookahead for the opening placements
  bool likely = false; int deep = 0; float accept = .002f, offer = .002f; int offers = 5; };
struct Searcher;
struct Table;
// Called at every recorded decision with the policy's scored moves in place; may replace the move (look-ahead learning).
struct Hook { virtual void look(Table& t, const View& w, int p, Choice& c) = 0; virtual ~Hook() {} };

struct Table {
  Hook* hook = nullptr;
  std::vector<View>* views = nullptr;  // when set, the full view behind every recorded node
  Board b; State s; Policy pol[4]; Rng* g; bool rec = false; std::vector<Node> chain[4]; Player who[4]; GameOut out;
  float sib = 0; std::vector<Extra> extra; std::vector<View> extraView; bool luckAll = false, rolls = true; int maxTurns = 250, rounds = 0, stopSeat = -1, stopEnds = 0; float stopValue = 0; big::Eval* judge = nullptr;  // judge: larger network for the value where a rollout stops
  Rng dice{1}; std::shared_ptr<Searcher> look;
  inline Choice searched(const View& w, int p, const Choice& c);
  inline float answered(const View& w, int p, int q, const Offer& o);
  State atEnd; bool haveEnd = false; int steps = 0, maxSteps = 1 << 30; const char* stuck = nullptr;
  long ver = 0, rootVer[4];  // rootVer: the state a seat's root was computed for

  void push(int p, const Policy& q, const float* x, bool te, const float* e = nullptr, int roll = 0, const View* vw = nullptr) { if (!rec) return; if (views) views[p].push_back(*vw); chain[p].emplace_back(); Node& n = chain[p].back(); for (int i = 0; i < NX; i++) n.x[i] = x[i]; memcpy(n.p, q.ev.prob, 16); memcpy(n.e, e ? e : q.ev.prob, 16); n.roll = roll; n.turnEnd = te; n.setup = s.turn == 0 && s.phase <= ROLL; n.cut = q.explored; pol[p].explored = false; for (int v = 0; v < NV; v++) n.code[v] = relCode(q.ev.c0[v], p); }
  // Record the position seat p has just reached by its own move; leaves p's root on it.
  void reached(int p, bool te = false, bool commit = false, const float* e = nullptr) { if (!rec || s.phase == OVER || !who[p].net || who[p].quiet) return; View w; w.from(s, p); w.commit = commit; pol[p].ev.root(b, w); rootVer[p] = commit ? -1 : ver; pol[p].ev.rootValue(); push(p, pol[p], pol[p].ev.x0, te, e, 0, &w); }

  // Seat p rolls d. When recording, every seat notes the position after the roll and its average over all rolls beforehand, so that
  // training can leave the luck of the dice out of its targets.
  void rollDice(int p, int d) {
    if (rec && rolls) { static const float P[13] = {0, 0, 1 / 36.f, 2 / 36.f, 3 / 36.f, 4 / 36.f, 5 / 36.f, 6 / 36.f, 5 / 36.f, 4 / 36.f, 3 / 36.f, 2 / 36.f, 1 / 36.f};
      for (int v = 0; v < 4; v++) if (who[v].net && !who[v].quiet) { Policy& Q = pol[v]; View w; w.from(s, v); w.commit = v == p; if (v != p) Q.ev.root(b, w); rootVer[v] = -1; float e[4] = {}, now[4], none[4]; bool haveNone = false; static thread_local float x[NX]; View got;
        for (int k = 2; k <= 12; k++) { View y = w; bool any = y.roll(b, k); if (any || !haveNone || k == d) { Q.ev.eval(b, y); if (!any) memcpy(none, Q.ev.prob, 16), haveNone = true; } else memcpy(Q.ev.prob, none, 16);
          for (int j = 0; j < 4; j++) e[j] += P[k] * Q.ev.prob[j]; if (k == d) got = y, memcpy(now, Q.ev.prob, 16), memcpy(x, Q.ev.x, sizeof x); }
        memcpy(Q.ev.prob, now, 16); push(v, Q, x, false, e, v == p ? 1 : 2, &got); } }
    s.apply(b, p, Act{A_ROLL}, d); ver++; rounds = who[p].offerRounds; }

  // For one of the best few moves other than the chosen one: its real result, scored by the best sure follow-up this turn or, once
  // the turn is over, by the average over the next player's roll.
  void sibling(int p, const View& w, const Choice& c) {
    Policy& P = pol[p]; auto& cs = P.cs; int pick = -1, n = 0; for (int i = 0; i < int(cs.size()); i++) if (cs[i].v > c.v - .05f && cs[i].v < 1 && memcmp(cs[i].a, c.a, sizeof(Act) * c.n) && g->below(++n) == 0) pick = i; if (pick < 0) return; const Choice& k = cs[pick]; if (k.a[0].t == A_ROLL) return;
    State z = s; for (int i = 0; i < k.n && z.phase != OVER; i++) { Act x = k.a[i]; z.apply(b, p, x, x.t == A_STEAL ? z.sampleCard(x.a, *g) : x.t == A_BUYDEV ? z.sampleDev(*g) : 0); } if (z.phase == OVER) return; View y; y.from(z, p);
    Extra e; P.ev.eval(b, y); for (int i = 0; i < NX; i++) e.x[i] = P.ev.x[i]; for (int v = 0; v < NV; v++) e.code[v] = relCode(y.vcode[v], p); float best = -1;
    if (y.phase == ROLL) { memset(e.y, 0, sizeof e.y); static const float Q[13] = {0, 0, 1 / 36.f, 2 / 36.f, 3 / 36.f, 4 / 36.f, 5 / 36.f, 6 / 36.f, 5 / 36.f, 4 / 36.f, 3 / 36.f, 2 / 36.f, 1 / 36.f}; for (int d = 2; d <= 12; d++) { View q = y; q.roll(b, d); P.ev.eval(b, q); for (int j = 0; j < 4; j++) e.y[j] += Q[d] * P.ev.prob[j]; } }
    else if (y.phase == MAIN) { int own[5]; for (int r = 0; r < 5; r++) own[r] = z.hand[p][r]; Act a[512]; int m = legal(b, y, p, own, y.dOld, a); for (int i = 0; i < m; i++) { if (a[i].t == A_KNIGHT || a[i].t == A_RB || a[i].t == A_BUYDEV) continue; View q = y; vapply(b, q, a[i]); if (a[i].t == A_YOP || a[i].t == A_MONO) q.seen(); float v = P.score(q); if (v > best) best = v, memcpy(e.y, P.ev.prob, 16); } }
    else return;
    extra.push_back(e); if (views) extraView.push_back(y); }

  void exec(int p, const Choice& c) { for (int i = 0; i < c.n && s.phase != OVER; i++) { Act x = c.a[i]; int ch = 0; if (x.t == A_STEAL) ch = s.sampleCard(x.a, *g); else if (x.t == A_BUYDEV) ch = s.sampleDev(*g); else if (x.t == A_ROLL) ch = dice.dice(); s.apply(b, p, x, ch); ver++; } }

  bool tradeRound(int p, const View& w, float base) {
    static thread_local std::vector<Offer> of; Policy& P = pol[p]; P.offers(w, base, of); View rv[4]; float r0[4]; bool ready[4] = {};
    for (int i = 0; i < int(of.size()) && i < P.maxOffers; i++) { const Offer& o = of[i]; int bq = -1; float bv = base + P.offerMargin * .5f; out.offers++;
      for (int q = 0; q < 4; q++) if (q != p && who[q].trade) { bool has = true; for (int r = 0; r < 5; r++) has &= s.hand[q][r] >= o.get[r]; if (!has) continue;
        Policy& Q = pol[q]; if (!ready[q]) { ready[q] = true; rv[q].from(s, q); if (rootVer[q] != ver) Q.ev.root(b, rv[q]), rootVer[q] = ver; r0[q] = Q.ev.rootValue(); }
        float gain = Q.score(Policy::traded(rv[q], p, q, o.give, o.get)) - r0[q]; if (who[q].answerSims > 0 && std::fabs(gain) < who[q].gap) gain = answered(rv[q], p, q, o); if (gain <= Q.acceptMargin) continue;
        float v = P.score(Policy::traded(w, p, q, o.give, o.get)); if (v > bv) bv = v, bq = q; }
      if (bq < 0) continue;
      s.trade(p, bq, o.give, o.get); ver++; out.trades++; reached(bq); reached(p); return true; }
    return false; }

  GameOut play(const Board& board, Rng& rng, bool record) {
    b = board; g = &rng; rec = record; extra.clear(); extraView.clear(); s.init(b); out = {}; for (int p = 0; p < 4; p++) { chain[p].clear(); if (views) views[p].clear(); pol[p].b = &b; pol[p].ev.n = who[p].net; pol[p].rng = &rng; pol[p].eps = who[p].eps; pol[p].likely = who[p].likely; pol[p].deep = who[p].deep; pol[p].acceptMargin = who[p].accept; pol[p].offerMargin = who[p].offer; pol[p].maxOffers = who[p].offers; pol[p].ev.evals = 0; pol[p].ev.reset(); rootVer[p] = -1; }
    dice = Rng(rng.next()); rounds = 0; loop(); return finish(); }

  GameOut finish() {
    out.winner = s.winner; out.turns = s.turn; int bestv = -1; for (int p = 0; p < 4; p++) { out.vp[p] = s.vp(p); out.evals += pol[p].ev.evals; bestv = std::max(bestv, out.vp[p]); }
    return out; }

  void loop() {
    while (s.phase != OVER && s.turn < maxTurns) { if (++steps > maxSteps) { stuck = "too many steps"; return; } int p = s.cur; Policy& P = pol[p]; View w;
      if (s.phase == DISCARD) { for (int q = 0; q < 4; q++) if (s.disc[q]) { int d[5]; w.from(s, q); pol[q].ev.root(b, w); pol[q].discard(w, s.disc[q], d); if (d[0] + d[1] + d[2] + d[3] + d[4] != s.disc[q]) { stuck = "an owed discard cannot be paid"; return; } out.decisions++; for (int r = 0; r < 5; r++) while (d[r]--) s.apply(b, q, Act{A_DISCARD, uint8_t(r)}); ver++; reached(q); } continue; }
      w.from(s, p);
      if (s.phase == ROLL && (s.devPlayed || !(s.dev[p][KNIGHT] + s.dev[p][ROADB] + s.dev[p][YOP] + s.dev[p][MONO]))) { reached(p, false, true); rollDice(p, dice.dice()); continue; }
      if (who[p].openNet) { const Net* want = s.phase <= SETUP_R ? who[p].openNet : who[p].net; if (P.ev.n != want) P.ev.n = want, P.ev.reset(), rootVer[p] = -1; }
      if (rootVer[p] != ver) P.ev.root(b, w), rootVer[p] = ver; Choice c = P.decide(w); out.decisions++; if (rec && sib > 0 && P.cs.size() > 1 && s.phase >= ROLL && g->uni() < sib) sibling(p, w, c); if ((s.phase <= SETUP_R ? who[p].openSims : who[p].sims) > 0 && P.cs.size() > 1) c = searched(w, p, c); if (rec && hook && P.cs.size() > 1) hook->look(*this, w, p, c);
      if (s.phase == MAIN && who[p].trade && rounds > 0 && s.hsize[p] && (c.a[0].t == A_END || c.a[0].t == A_BANK)) { rounds--; if (tradeRound(p, w, c.v)) continue; }
      if (c.a[0].t == A_ROLL) { reached(p, false, true); rollDice(p, dice.dice()); continue; }
      if (p == stopSeat && c.a[0].t == A_END && stopEnds == 1) atEnd = s, haveEnd = true;   // look-ahead: the position a judge sees, the turn still mine
      exec(p, c); reached(p, c.a[0].t == A_END, false, luckAll && c.chance ? c.e : nullptr);
      if (p == stopSeat && c.a[0].t == A_END && s.phase != OVER && !--stopEnds) { View y; y.from(s, p); if (judge) { judge->reset(); judge->root(b, y); stopValue = judge->rootValue(); return; } P.ev.root(b, y); rootVer[p] = ver; stopValue = P.ev.rootValue(); return; } }
  }
};
