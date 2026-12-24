// What Release 24's playout network thinks of each of our next moves: the scores a beam needs to propose whole-turn plans.
// It uses the playout code as it is (native/lookahead, pinned there); only this entry is new.
#include "../lookahead/lookahead.cpp"

extern "C" {
// At the view last given to ``la_view``: the network's win chance after each candidate of ours. A card with several steps (a knight
// with its robber, road building with its roads) has one entry per continuation, all under the card's own code. ``roads``: free
// roads still to place, 0 for an ordinary decision. Writes codes and values, at most ``cap``; returns how many there are.
int pr_moves(Look* L, int roads, int* code, float* value, int cap) {
  View w = L->w; if (roads) w.phase = FREE_ROAD, w.freeRoads = roads, w.ret = MAIN;
  Policy& p = L->t.pol[0]; p.b = &L->b; p.ev.n = &L->net; p.ev.reset(); p.ev.root(L->b, w); p.wide = true; std::vector<Choice> all; p.candidates(w, all); p.wide = false; p.ev.reset();
  int n = 0; for (auto& c : all) { if (n < cap) code[n] = c.a[0].t << 16 | c.a[0].a << 8 | c.a[0].b, value[n] = c.v; n++; } return n; }
}
