// Board graph (19 hexes, 54 vertices, 72 edges) with the same numbering as catan-ai's engine.py, plus board generation
// that follows the OpenHex reference engine (Apache-2.0): spiral numbers from a random corner, nine fixed port sites.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <vector>
typedef unsigned __int128 u128;
typedef uint64_t u64;
constexpr int NH = 19, NV = 54, NE = 72;
enum Res { BRICK, WOOD, SHEEP, WHEAT, ORE, DESERT };
enum Dev { KNIGHT, VPCARD, ROADB, YOP, MONO };
constexpr int COST[4][5] = {{1, 1, 0, 0, 0}, {1, 1, 1, 1, 0}, {0, 0, 0, 2, 3}, {0, 0, 1, 1, 1}};  // road sett city dev
constexpr int DECK[5] = {14, 5, 2, 2, 2};
inline int pips(int n) { return n < 2 ? 0 : 6 - std::abs(7 - n); }
inline int numIdx(int n) { return n < 7 ? n - 2 : n - 3; }  // 2..12 without 7 -> 0..9
#define FORBITS(v, m) for (u64 _m##v = (m); _m##v; _m##v &= _m##v - 1) if (int v = __builtin_ctzll(_m##v); true)

struct Rng {  // xoshiro256++
  u64 s[4];
  explicit Rng(u64 seed = 1) { for (auto& x : s) { seed += 0x9e3779b97f4a7c15ull; u64 z = seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; x = z ^ (z >> 31); } }
  static u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
  u64 next() { u64 r = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
  int below(int n) { return int((u128(next()) * u128(n)) >> 64); }
  double uni() { return (next() >> 11) * 0x1.0p-53; }
  int dice() { return 2 + below(6) + below(6); }
};

struct Topo {
  int hq[NH], hr[NH], hv[NH][6], ev[NE][2], vn[NV][3], ve[NV][3], vdeg[NV], vh[NV][3], vhn[NV], eidx[NV][NV];
  u64 adj[NV], hexV[NH];
  u128 vEdges[NV];
  int oh2hex[NH], hexNb[NH][6], hexNbN[NH];  // OpenHex tile order -> our hex
  int portV[9][2];
  double px[NV], py[NV];
  int vertexAt(double x, double y) const { for (int i = 0; i < NV; i++) if (std::fabs(px[i] - x) < .05 && std::fabs(py[i] - y) < .05) return i; return -1; }
  int hexAt(int q, int r) const { for (int i = 0; i < NH; i++) if (hq[i] == q && hr[i] == r) return i; return -1; }
  int vertexCube(int x, int y, int z) const { double s = std::sqrt(3.0) / 2; return vertexAt(s * x - s * z, -.5 * x + y - .5 * z); }
  Topo() {
    memset(this, 0, sizeof *this);
    std::map<std::pair<long, long>, int> pts; int nh = 0, nv = 0;
    for (int q = -2; q <= 2; q++) for (int r = -2; r <= 2; r++) if (-q - r >= -2 && -q - r <= 2) {
      hq[nh] = q; hr[nh] = r; double cx = std::sqrt(3.0) * (q + r / 2.0), cy = 1.5 * r;
      for (int c = 0; c < 6; c++) { double a = (60 * c - 30) * M_PI / 180, x = cx + std::cos(a), y = cy + std::sin(a);
        auto k = std::make_pair(std::lround(x * 1000), std::lround(y * 1000));
        if (!pts.count(k)) { pts[k] = nv; px[nv] = x; py[nv] = y; nv++; }
        hv[nh][c] = pts[k]; }
      nh++; }
    std::set<std::pair<int, int>> es;
    for (int h = 0; h < NH; h++) for (int c = 0; c < 6; c++) { int a = hv[h][c], b = hv[h][(c + 1) % 6]; es.insert({std::min(a, b), std::max(a, b)}); vh[a][vhn[a]++] = h; hexV[h] |= 1ull << a; }
    memset(eidx, -1, sizeof eidx); int e = 0;
    for (int v = 0; v < NV; v++) adj[v] = 1ull << v;
    for (auto& p : es) { int a = p.first, b = p.second; ev[e][0] = a; ev[e][1] = b; eidx[a][b] = eidx[b][a] = e; vEdges[a] |= u128(1) << e; vEdges[b] |= u128(1) << e;
      vn[a][vdeg[a]] = b; ve[a][vdeg[a]++] = e; vn[b][vdeg[b]] = a; ve[b][vdeg[b]++] = e; adj[a] |= 1ull << b; adj[b] |= 1ull << a; e++; }
    static const int oh[NH][3] = {{0,0,0},{1,-1,0},{1,0,-1},{0,1,-1},{-1,1,0},{-1,0,1},{0,-1,1},{2,-2,0},{2,-1,-1},{2,0,-2},{1,1,-2},{0,2,-2},{-1,2,-1},{-2,2,0},{-2,1,1},{-2,0,2},{-1,-1,2},{0,-2,2},{1,-2,1}};
    for (int i = 0; i < NH; i++) oh2hex[i] = hexAt(oh[i][0], oh[i][1]);
    static const int pt[9][2][3] = {{{2,-2,1},{2,-2,2}},{{3,-1,-1},{3,-1,0}},{{3,0,-2},{3,1,-2}},{{1,2,-2},{2,2,-2}},{{-1,3,-1},{0,3,-1}},{{-2,3,0},{-2,3,1}},{{-2,1,2},{-2,2,2}},{{-1,-1,3},{-1,0,3}},{{0,-2,3},{1,-2,3}}};
    for (int i = 0; i < 9; i++) for (int k = 0; k < 2; k++) portV[i][k] = vertexCube(pt[i][k][0], pt[i][k][1], pt[i][k][2]);
    static const int d[6][2] = {{1,0},{1,-1},{0,-1},{-1,0},{-1,1},{0,1}};
    for (int h = 0; h < NH; h++) for (auto& x : d) { int n = hexAt(hq[h] + x[0], hr[h] + x[1]); if (n >= 0) hexNb[h][hexNbN[h]++] = n; }
    if (nh != NH || nv != NV || e != NE) { fprintf(stderr, "bad topology\n"); abort(); }
  }
};
inline const Topo T;

struct Board {
  uint8_t res[NH], num[NH], nBy[13], by[13][4];
  int8_t port[NV];       // -1 none, 0..4 a 2:1 port, 5 a 3:1 port
  u64 portMask[6];
  uint8_t vp[NV][5], vtot[NV];  // pips by resource at each vertex
  uint8_t desert;
  void finish() {
    memset(nBy, 0, sizeof nBy); memset(portMask, 0, sizeof portMask); memset(vp, 0, sizeof vp); memset(vtot, 0, sizeof vtot);
    for (int h = 0; h < NH; h++) { if (res[h] == DESERT) { desert = h; num[h] = 0; continue; }
      by[num[h]][nBy[num[h]]++] = h; for (int v : T.hv[h]) { vp[v][res[h]] += pips(num[h]); vtot[v] += pips(num[h]); } }
    for (int v = 0; v < NV; v++) if (port[v] >= 0) portMask[port[v]] |= 1ull << v;
  }
  static Board random(Rng& g) {
    Board b; auto shuffle = [&](int* a, int n) { for (int i = n - 1; i > 0; i--) std::swap(a[i], a[g.below(i + 1)]); };
    int terr[NH] = {WOOD,WOOD,WOOD,WOOD,BRICK,BRICK,BRICK,SHEEP,SHEEP,SHEEP,SHEEP,WHEAT,WHEAT,WHEAT,WHEAT,ORE,ORE,ORE,DESERT}; shuffle(terr, NH);
    for (int i = 0; i < NH; i++) b.res[T.oh2hex[i]] = terr[i];
    int c = g.below(6), spiral[NH], n = 0, num[18] = {5,2,6,3,8,10,9,12,11,4,8,10,9,4,5,6,3,11};
    for (int i = 0; i < 12; i++) spiral[n++] = T.oh2hex[7 + (c * 2 + i) % 12];
    for (int i = 0; i < 6; i++) spiral[n++] = T.oh2hex[1 + (c + i) % 6];
    spiral[n++] = T.oh2hex[0];
    for (;;) { int k = 0; for (int i = 0; i < NH; i++) { int h = spiral[i]; b.num[h] = b.res[h] == DESERT ? 0 : num[k++]; }
      bool bad = false; for (int h = 0; h < NH; h++) if (b.num[h] == 6 || b.num[h] == 8) for (int j = 0; j < T.hexNbN[h]; j++) { int m = b.num[T.hexNb[h][j]]; bad |= m == 6 || m == 8; }
      if (!bad) break; shuffle(num, 18); }
    int kind[9] = {5,5,5,5,0,1,2,3,4}; shuffle(kind, 9); memset(b.port, -1, sizeof b.port);
    for (int i = 0; i < 9; i++) for (int k = 0; k < 2; k++) b.port[T.portV[i][k]] = kind[i];
    b.finish(); return b;
  }
};
