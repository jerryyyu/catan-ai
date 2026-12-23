// Plays opening moves to the end of the game: same board, same earlier placements, same dice and card draws, different move.
// It uses Release 24's playout code as it is (native/lookahead, pinned there); only this entry is new.
#include "../lookahead/lookahead.cpp"

extern "C" {
// ``placed``: the n placements so far in the order they were made, a vertex, its edge, the next vertex, and so on (edges in the
// planner's numbering). ``options``: k legal moves for the seat to place next, vertices if n is even, edges if it is odd. Each is
// played ``sims`` times to the end, all four seats moving with the playout network, the rest of the setup included.
// won [k][sims]: whether that seat won. Returns the average number of turns times 1000, or a negative number: -1 an illegal
// placement, -2 an illegal option, -3 a playout did not end.
int op_play(Look* L, const int* placed, int n, const int* options, int k, int sims, u64 seed, uint8_t* won) {
  Table& t = L->t; t.b = L->b; t.rec = false; State s0; s0.init(L->b); Act a[80];
  auto act = [&](int i, int x) { return Act{uint8_t(i & 1 ? A_ROAD : A_SETT), uint8_t(i & 1 ? L->edge[x] : x)}; };
  auto legalHere = [&](Act x) { int m = legal(L->b, s0, s0.cur, s0.hand[s0.cur], s0.dev[s0.cur], a); for (int i = 0; i < m; i++) if (a[i] == x) return true; return false; };
  for (int i = 0; i < n; i++) { Act x = act(i, placed[i]); if (s0.phase > SETUP_R || !legalHere(x)) return -1; s0.apply(L->b, s0.cur, x); }
  if (s0.phase > SETUP_R) return -1;
  int me = s0.cur; long turns = 0; for (int i = 0; i < k; i++) if (!legalHere(act(n, options[i]))) return -2;
  for (int p = 0; p < 4; p++) { t.who[p] = Player(); t.who[p].net = &L->net; t.who[p].offerRounds = 1; Policy& q = t.pol[p]; q.likely = true; q.b = &t.b; q.ev.n = &L->net; q.maxOffers = 3; q.eps = 0; q.ev.reset(); }
  Rng g(seed); for (int j = 0; j < sims; j++) { u64 sd = g.next(), so = g.next();
    for (int i = 0; i < k; i++) { t.s = s0; t.dice = Rng(sd); Rng o(so); t.g = &o; t.out = {}; t.ver++; t.rounds = 0; t.stopSeat = -1; t.stopEnds = 0; t.maxTurns = 1000; t.haveEnd = false; t.stuck = nullptr; t.steps = 0; t.maxSteps = 20000;
      t.s.apply(t.b, me, act(n, options[i])); t.loop(); if (t.s.phase != OVER) return -3; won[i * sims + j] = t.s.winner == me; turns += t.s.turn; } }
  return int(1000 * turns / (long(sims) * k)); }
}
