// Seat-relative features of a View, and the value network with a difference-updated first layer.
#pragma once
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <string>
#include "game.h"
#include "clock.h"

// Is everything a race clock of seat p depends on the same in both views?
inline int robbed(const View& w, int p) { return (w.build(p) & T.hexV[w.robber]) ? 1 + w.robber : 0; }
inline bool sameSeat(const View& a, const View& b, int p) {
  return !memcmp(a.h[p], b.h[p], sizeof a.h[p]) && a.sett[p] == b.sett[p] && a.city[p] == b.city[p] && robbed(a, p) == robbed(b, p) && a.lr == b.lr && a.la == b.la && !memcmp(a.rlen, b.rlen, 4) && !memcmp(a.knights, b.knights, 4) && a.roads[p] == b.roads[p]
    && a.devOld[p] + a.devNew[p] == b.devOld[p] + b.devNew[p] && a.deckLeft == b.deckLeft && !memcmp(a.unseen, b.unseen, sizeof a.unseen) && !memcmp(&a.geo[p], &b.geo[p], sizeof(Geo)) && (p != a.me || (!memcmp(a.dOld, b.dOld, 5) && !memcmp(a.dNew, b.dNew, 5))); }
// A few hand-set terms: only an interim opponent and a sanity bar, never a training signal.
inline float heuristic(const Board& b, const View& w) {
  float sc[4];
  for (int i = 0; i < 4; i++) { int p = (w.me + i) & 3; const Geo& g = w.geo[p]; float inc[5] = {}; for (int r = 0; r < 5; r++) for (int k = 0; k < 10; k++) { static const float pp[10] = {1, 2, 3, 4, 5, 5, 4, 3, 2, 1}; inc[r] += g.cnt[r * 10 + k] * pp[k]; }
    int rr = b.res[w.robber]; if (rr != DESERT) inc[rr] -= pips(b.num[w.robber]) * (__builtin_popcountll(w.sett[p] & T.hexV[w.robber]) + 2 * __builtin_popcountll(w.city[p] & T.hexV[w.robber]));
    float s = i ? w.publicVP(p) + .2f * (w.devOld[p] + w.devNew[p]) : w.vp() + .35f * (w.dOld[0] + w.dNew[0] + w.dOld[2] + w.dNew[2] + w.dOld[3] + w.dNew[3] + w.dOld[4] + w.dNew[4]);
    for (float x : inc) s += .22f * std::sqrt(std::max(0.f, x)) + .035f * x;
    s += .5f * g.spot[0][1] + .3f * g.spot[1][1] + .2f * g.spot[2][1] + .04f * w.rlen[p] + .1f * __builtin_popcount(g.port);
    if (!i) { float best = 9; static const float gain[4] = {.1f, 1, 1, .4f}; float hs = 0; for (int k = 0; k < 4; k++) { float d = 0; for (int r = 0; r < 5; r++) d += std::max(0.f, COST[k][r] - w.h[p][r]); hs = std::max(hs, gain[k] * (1 - d * .25f)); best = std::min(best, d); } s += .5f * hs + .03f * std::min<int>(w.hsize[p], 7) - .08f * std::max(0, w.hsize[p] - 7); }
    else s += .03f * w.hsize[p];
    sc[i] = s; }
  float o = std::max({sc[1], sc[2], sc[3]}) * .5f + (sc[1] + sc[2] + sc[3]) / 6; return 1 / (1 + std::exp(-(sc[0] - o) * .5f));
}

#ifndef CLOCK
#define CLOCK 0   // 0 no race clock, 1 as first-layer inputs, 2 fed past the first layer
#endif
#ifndef WIDTH
#define WIDTH 320
#endif
#ifndef WIDTH2
#define WIDTH2 32
#endif
#include "net_body.h"
