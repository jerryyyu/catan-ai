// C++17 direct-to-float32/float64 observation encoder & delta patchers for catan_ai.encoding.
// Exact parity with src/catan_ai/encoding.py (_encode_core, encode_world, spot_row, trade offers):
//   - fast_encode_world_one: arbitrary Game/world state directly to contiguous f32/f64[1324]
//   - fast_encode_setup_spots: O(20 floats) delta-patcher for setup settlement candidates
//   - fast_encode_trade_offers: O(17 floats) delta-patcher for Stage 1 (ours) and Stage 2 (recipient)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int N_TILES = 19;
constexpr int N_VERTS = 54;
constexpr int N_EDGES = 72;
constexpr int N_PLAYERS = 4;
constexpr int N_RES = 5;
constexpr int OFF_VERTS = N_TILES * 8;                    // 152
constexpr int OFF_EDGES = OFF_VERTS + N_VERTS * 14;       // 908
constexpr int OFF_PLAYERS = OFF_EDGES + N_EDGES * 4;      // 1196
constexpr int G0_OWN_CARDS = OFF_PLAYERS + N_PLAYERS * 27; // 1304
constexpr int TOTAL_SIZE = G0_OWN_CARDS + 20;             // 1324

static inline int popcount64(uint64_t x) {
    return __builtin_popcountll(x);
}

// Exact CPython 3.14 Neumaier summation (catan_ai.numeric.csum) for finite doubles.
// Bit i of int_mask marks vals[i] as an exact Python int (0 means float).
static inline double csum_f64(const double* vals, int n, int int_mask = 0) {
    double s = 0.0;
    double c = 0.0;
    bool seen_float = false;
    for (int i = 0; i < n; ++i) {
        double x = vals[i];
        if (!seen_float) {
            s += x;
            if (!((int_mask >> i) & 1)) {
                seen_float = true;
            }
            continue;
        }
        double t = s + x;
        if (std::fabs(s) >= std::fabs(x)) {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    if (c != 0.0 && std::isfinite(c)) {
        s += c;
    }
    return s;
}

// Exact port of catan_ai.scoring.longest_road over compact vertex adjacency (max degree 3).
struct RoadGraph {
    uint8_t deg[N_VERTS]{};
    uint8_t nbr[N_VERTS][3]{};
    uint8_t eid[N_VERTS][3]{};
    uint64_t blocked = 0;

    int walk(int v, uint32_t used) const {
        if (used != 0 && ((blocked >> v) & 1ULL)) return 0;
        int best = 0;
        const int d = deg[v];
        for (int i = 0; i < d; ++i) {
            const uint32_t bit = 1u << eid[v][i];
            if (!(used & bit)) {
                int len = 1 + walk(nbr[v][i], used | bit);
                if (len > best) best = len;
            }
        }
        return best;
    }
};

static int compute_longest_road(int n_roads, const int32_t* road_eids,
                                const int32_t* edge_u, const int32_t* edge_v,
                                uint64_t blocked_mask) {
    if (n_roads <= 1) return n_roads;
    RoadGraph g;
    g.blocked = blocked_mask;
    uint8_t starts[N_VERTS];
    int n_starts = 0;
    for (int i = 0; i < n_roads; ++i) {
        const int e = road_eids[i];
        const int u = edge_u[e];
        const int v = edge_v[e];
        if (g.deg[u] == 0) starts[n_starts++] = static_cast<uint8_t>(u);
        if (g.deg[v] == 0) starts[n_starts++] = static_cast<uint8_t>(v);
        if (g.deg[u] < 3) {
            g.nbr[u][g.deg[u]] = static_cast<uint8_t>(v);
            g.eid[u][g.deg[u]] = static_cast<uint8_t>(i);
            ++g.deg[u];
        }
        if (g.deg[v] < 3) {
            g.nbr[v][g.deg[v]] = static_cast<uint8_t>(u);
            g.eid[v][g.deg[v]] = static_cast<uint8_t>(i);
            ++g.deg[v];
        }
    }
    std::sort(starts, starts + n_starts, [&](uint8_t a, uint8_t b) {
        int ka = (g.deg[a] != 1 && !((blocked_mask >> a) & 1ULL)) ? 1 : 0;
        int kb = (g.deg[b] != 1 && !((blocked_mask >> b) & 1ULL)) ? 1 : 0;
        if (ka != kb) return ka < kb;
        return g.deg[a] < g.deg[b];
    });
    int best_all = 0;
    for (int i = 0; i < n_starts; ++i) {
        int len = g.walk(starts[i], 0u);
        if (len > best_all) {
            best_all = len;
            if (best_all == n_roads) return n_roads;
        }
    }
    return best_all;
}

static inline void write_row_outputs(const double* row, float* out_f32, double* out_f64, int idx) {
    if (out_f64) {
        std::memcpy(out_f64 + static_cast<size_t>(idx) * TOTAL_SIZE, row, sizeof(double) * TOTAL_SIZE);
    }
    if (out_f32) {
        float* dst = out_f32 + static_cast<size_t>(idx) * TOTAL_SIZE;
        for (int i = 0; i < TOTAL_SIZE; ++i) dst[i] = static_cast<float>(row[i]);
    }
}

}  // namespace

struct FastEncodeBoard {
    double tmpl[TOTAL_SIZE];
    uint64_t adj_mask[N_VERTS];
    uint64_t port_masks[6];  // 0=generic, 1..5=brick..ore
    int32_t vtile_cnt[N_VERTS];
    int32_t vtile_id[N_VERTS * 3];
    int32_t vtile_res[N_VERTS * 3];
    int32_t vtile_pips[N_VERTS * 3];
    int32_t vgrant_cnt[N_VERTS * N_RES];
    int32_t edge_u[N_EDGES];
    int32_t edge_v[N_EDGES];
};

extern "C" {

FastEncodeBoard* fast_encode_create_board(
    const double* tmpl_1324,
    const uint64_t* adj_mask_54,
    const uint64_t* port_masks_6,
    const int32_t* vtile_cnt_54,
    const int32_t* vtile_id_54x3,
    const int32_t* vtile_res_54x3,
    const int32_t* vtile_pips_54x3,
    const int32_t* vgrant_cnt_54x5,
    const int32_t* edge_u_72,
    const int32_t* edge_v_72) {
    if (!tmpl_1324 || !adj_mask_54 || !port_masks_6 || !vtile_cnt_54 || !vtile_id_54x3
        || !vtile_res_54x3 || !vtile_pips_54x3 || !vgrant_cnt_54x5 || !edge_u_72 || !edge_v_72) {
        return nullptr;
    }
    for (int v = 0; v < N_VERTS; ++v) {
        if (vtile_cnt_54[v] < 0 || vtile_cnt_54[v] > 3) return nullptr;
    }
    for (int e = 0; e < N_EDGES; ++e) {
        if (edge_u_72[e] < 0 || edge_u_72[e] >= N_VERTS || edge_v_72[e] < 0 || edge_v_72[e] >= N_VERTS) {
            return nullptr;
        }
    }
    auto* b = new FastEncodeBoard();
    std::memcpy(b->tmpl, tmpl_1324, sizeof(b->tmpl));
    std::memcpy(b->adj_mask, adj_mask_54, sizeof(b->adj_mask));
    std::memcpy(b->port_masks, port_masks_6, sizeof(b->port_masks));
    std::memcpy(b->vtile_cnt, vtile_cnt_54, sizeof(b->vtile_cnt));
    std::memcpy(b->vtile_id, vtile_id_54x3, sizeof(b->vtile_id));
    std::memcpy(b->vtile_res, vtile_res_54x3, sizeof(b->vtile_res));
    std::memcpy(b->vtile_pips, vtile_pips_54x3, sizeof(b->vtile_pips));
    std::memcpy(b->vgrant_cnt, vgrant_cnt_54x5, sizeof(b->vgrant_cnt));
    std::memcpy(b->edge_u, edge_u_72, sizeof(b->edge_u));
    std::memcpy(b->edge_v, edge_v_72, sizeof(b->edge_v));
    return b;
}

void fast_encode_destroy_board(FastEncodeBoard* b) {
    delete b;
}

// General-purpose exact encode_world -> float32[1324] and/or float64[1324].
int fast_encode_world_one(
    const FastEncodeBoard* b,
    int seat,
    int robber_tile,
    int turn,
    int lr_holder,   // -1 if None
    int la_holder,   // -1 if None
    const uint64_t* sett_mask_4,
    const uint64_t* city_mask_4,
    const int32_t* n_roads_4,
    const int32_t* road_eids_4x16,
    const int32_t* pts_4,
    const int32_t* knights_4,
    const int32_t* dev_counts_4,
    const double* res_counts_4,
    const double* hands_4x5,
    const int32_t* own_dev_5,
    int hand_int_mask,
    float* out_f32,
    double* out_f64) {
    if (!b || seat < 0 || seat >= N_PLAYERS || robber_tile < 0 || robber_tile >= N_TILES) return -1;
    if (!sett_mask_4 || !city_mask_4 || !n_roads_4 || !road_eids_4x16 || !pts_4 || !knights_4
        || !dev_counts_4 || !res_counts_4 || !hands_4x5 || !own_dev_5) {
        return -1;
    }

    double x[TOTAL_SIZE];
    std::memcpy(x, b->tmpl, sizeof(x));
    x[robber_tile * 8 + 7] = 1.0;

    uint64_t forbidden_mask = 0;
    uint64_t occ[N_PLAYERS]{};
    uint64_t all_occ = 0;
    uint64_t road_verts[N_PLAYERS]{};

    for (int s = 0; s < N_PLAYERS; ++s) {
        const int rk = (s - seat) & 3;
        const int bs = OFF_VERTS + 2 * rk;
        const int bc = bs + 1;
        uint64_t sm = sett_mask_4[s];
        uint64_t cm = city_mask_4[s];
        if ((sm | cm) >> N_VERTS) return -1;
        occ[s] = sm | cm;
        all_occ |= occ[s];

        uint64_t tmp = sm;
        while (tmp) {
            int v = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            x[bs + v * 14] = 1.0;
            forbidden_mask |= b->adj_mask[v];
        }
        tmp = cm;
        while (tmp) {
            int v = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            x[bc + v * 14] = 1.0;
            forbidden_mask |= b->adj_mask[v];
        }
        const int nr = n_roads_4[s];
        if (nr < 0 || nr > 16) return -1;
        const int ebase = OFF_EDGES + rk;
        const int32_t* re = road_eids_4x16 + s * 16;
        uint64_t rv = 0;
        for (int i = 0; i < nr; ++i) {
            int e = re[i];
            if (e < 0 || e >= N_EDGES) return -1;
            x[ebase + e * 4] = 1.0;
            rv |= (1ULL << b->edge_u[e]) | (1ULL << b->edge_v[e]);
        }
        road_verts[s] = rv;
    }

    int own_rates[5] = {4, 4, 4, 4, 4};

    for (int k = 0; k < N_PLAYERS; ++k) {
        const int s = (seat + k) & 3;
        const uint64_t sm = sett_mask_4[s];
        const uint64_t cm = city_mask_4[s];
        const uint64_t bmask = sm | cm;
        const int n_sett = popcount64(sm);
        const int n_cits = popcount64(cm);
        const int nr = n_roads_4[s];

        double inc[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        uint64_t tmp = sm;
        while (tmp) {
            int v = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            int cnt = b->vtile_cnt[v];
            for (int t = 0; t < cnt; ++t) {
                if (b->vtile_id[v * 3 + t] != robber_tile) {
                    inc[b->vtile_res[v * 3 + t]] += b->vtile_pips[v * 3 + t];
                }
            }
        }
        tmp = cm;
        while (tmp) {
            int v = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            int cnt = b->vtile_cnt[v];
            for (int t = 0; t < cnt; ++t) {
                if (b->vtile_id[v * 3 + t] != robber_tile) {
                    inc[b->vtile_res[v * 3 + t]] += 2 * b->vtile_pips[v * 3 + t];
                }
            }
        }

        const int lr_len = compute_longest_road(nr, road_eids_4x16 + s * 16, b->edge_u, b->edge_v,
                                                all_occ & ~occ[s]);

        const int gen = (bmask & b->port_masks[0]) ? 3 : 4;
        int rates[5];
        bool any_3 = false;
        for (int r = 0; r < N_RES; ++r) {
            rates[r] = (bmask & b->port_masks[1 + r]) ? 2 : gen;
            if (rates[r] == 3) any_3 = true;
        }
        if (s == seat) {
            for (int r = 0; r < N_RES; ++r) own_rates[r] = rates[r];
        }

        const int open_sites = (n_sett >= 5 || nr == 0) ? 0 : popcount64(road_verts[s] & ~forbidden_mask);

        const int pb = OFF_PLAYERS + k * 27;
        const double* hs = hands_4x5 + s * N_RES;
        x[pb] = pts_4[s] / 10.0;
        x[pb + 1] = n_sett / 5.0;
        x[pb + 2] = n_cits / 4.0;
        x[pb + 3] = nr / 15.0;
        x[pb + 4] = lr_len / 15.0;
        x[pb + 5] = (lr_holder == s) ? 1.0 : 0.0;
        x[pb + 6] = (la_holder == s) ? 1.0 : 0.0;
        x[pb + 7] = knights_4[s] / 14.0;
        x[pb + 8] = dev_counts_4[s] / 25.0;
        x[pb + 9] = res_counts_4[s] / 19.0;
        for (int r = 0; r < N_RES; ++r) x[pb + 10 + r] = hs[r] / 19.0;
        for (int r = 0; r < N_RES; ++r) x[pb + 15 + r] = inc[r] / 30.0;
        x[pb + 20] = any_3 ? 1.0 : 0.0;
        for (int r = 0; r < N_RES; ++r) x[pb + 21 + r] = (rates[r] == 2) ? 1.0 : 0.0;
        x[pb + 26] = open_sites / 10.0;
    }

    for (int i = 0; i < 5; ++i) x[G0_OWN_CARDS + i] = static_cast<double>(own_dev_5[i]);
    for (int r = 0; r < N_RES; ++r) x[G0_OWN_CARDS + 5 + r] = own_rates[r] / 4.0;
    x[G0_OWN_CARDS + 10] = (turn < 400 ? turn : 400) / 400.0;
    x[G0_OWN_CARDS + 11 + seat] = 1.0;

    for (int r = 0; r < N_RES; ++r) {
        double col[4] = {hands_4x5[r], hands_4x5[5 + r], hands_4x5[10 + r], hands_4x5[15 + r]};
        double est = csum_f64(col, 4, hand_int_mask);
        x[G0_OWN_CARDS + 15 + r] = (est < 19.0) ? ((19.0 - est) / 19.0) : 0.0;
    }

    write_row_outputs(x, out_f32, out_f64, 0);
    return 0;
}

// O(20 floats) delta-patcher for setup settlement candidates (matches value_placement.spot_row).
int fast_encode_setup_spots(
    const FastEncodeBoard* b,
    const double* base_row_1324,
    int seat,
    int robber_tile,
    int setup_index,
    uint64_t base_forbidden_mask,
    uint64_t base_bmask_seat,
    const uint64_t* base_road_verts_4,
    const int32_t* base_n_sett_4,
    const int32_t* base_n_roads_4,
    int base_pts_seat,
    double base_res_cnt_seat,
    const double* base_hands_4x5,
    const double* base_inc_seat_5,
    const int32_t* bank_5,
    int n_cands,
    const int32_t* cand_verts,
    float* out_f32,
    double* out_f64) {
    if (!b || !base_row_1324 || !base_road_verts_4 || !base_n_sett_4 || !base_n_roads_4
        || !base_hands_4x5 || !base_inc_seat_5 || !bank_5 || !cand_verts) {
        return -1;
    }
    if (seat < 0 || seat >= N_PLAYERS || robber_tile < 0 || robber_tile >= N_TILES
        || setup_index < 0 || setup_index >= 8 || n_cands <= 0) {
        return -1;
    }
    for (int c = 0; c < n_cands; ++c) {
        if (cand_verts[c] < 0 || cand_verts[c] >= N_VERTS) return -1;
    }

    double row[TOTAL_SIZE];
    const int pb0 = OFF_PLAYERS;  // k=0 is always `seat`
    const double new_pts = (base_pts_seat + 1) / 10.0;
    const double new_n_sett_seat = (base_n_sett_4[seat] + 1) / 5.0;
    const int n_sett_seat_after = base_n_sett_4[seat] + 1;

    for (int c = 0; c < n_cands; ++c) {
        const int v = cand_verts[c];
        std::memcpy(row, base_row_1324, sizeof(row));

        // 1. Settlement flag at vertex v (rk=0 for placing seat)
        row[OFF_VERTS + v * 14] = 1.0;

        // 2. Seat points & settlement count
        row[pb0] = new_pts;
        row[pb0 + 1] = new_n_sett_seat;

        // 3. Adjacent grant on 2nd setup settlement (setup_index >= 4)
        int grant[5] = {0, 0, 0, 0, 0};
        int grant_total = 0;
        if (setup_index >= 4) {
            const int32_t* vg = b->vgrant_cnt + v * N_RES;
            for (int r = 0; r < N_RES; ++r) {
                if (vg[r] > 0 && bank_5[r] > 0) {
                    grant[r] = vg[r];
                    grant_total += vg[r];
                }
            }
        }
        if (grant_total > 0) {
            row[pb0 + 9] = (base_res_cnt_seat + grant_total) / 19.0;
            for (int r = 0; r < N_RES; ++r) {
                if (grant[r] > 0) {
                    double hs_new = base_hands_4x5[seat * N_RES + r] + grant[r];
                    row[pb0 + 10 + r] = hs_new / 19.0;
                    double col[4] = {
                        base_hands_4x5[r],
                        base_hands_4x5[5 + r],
                        base_hands_4x5[10 + r],
                        base_hands_4x5[15 + r],
                    };
                    col[seat] = hs_new;
                    double est = csum_f64(col, 4);
                    row[G0_OWN_CARDS + 15 + r] = (est < 19.0) ? ((19.0 - est) / 19.0) : 0.0;
                }
            }
        }

        // 4. Robber-adjusted income for seat
        double inc[5];
        for (int r = 0; r < N_RES; ++r) inc[r] = base_inc_seat_5[r];
        const int cnt = b->vtile_cnt[v];
        for (int t = 0; t < cnt; ++t) {
            if (b->vtile_id[v * 3 + t] != robber_tile) {
                inc[b->vtile_res[v * 3 + t]] += b->vtile_pips[v * 3 + t];
            }
        }
        for (int r = 0; r < N_RES; ++r) row[pb0 + 15 + r] = inc[r] / 30.0;

        // 5. Ports & own trade rates for seat
        const uint64_t bmask = base_bmask_seat | (1ULL << v);
        const int gen = (bmask & b->port_masks[0]) ? 3 : 4;
        bool any_3 = false;
        for (int r = 0; r < N_RES; ++r) {
            const int rate = (bmask & b->port_masks[1 + r]) ? 2 : gen;
            if (rate == 3) any_3 = true;
            row[pb0 + 21 + r] = (rate == 2) ? 1.0 : 0.0;
            row[G0_OWN_CARDS + 5 + r] = rate / 4.0;
        }
        row[pb0 + 20] = any_3 ? 1.0 : 0.0;

        // 6. Open settlement sites for all 4 players under updated forbidden mask
        const uint64_t new_forbidden = base_forbidden_mask | b->adj_mask[v];
        for (int k = 0; k < N_PLAYERS; ++k) {
            const int s = (seat + k) & 3;
            const int ns = (k == 0) ? n_sett_seat_after : base_n_sett_4[s];
            const int nr = base_n_roads_4[s];
            const int open_sites = (ns >= 5 || nr == 0) ? 0 : popcount64(base_road_verts_4[s] & ~new_forbidden);
            row[OFF_PLAYERS + k * 27 + 26] = open_sites / 10.0;
        }

        write_row_outputs(row, out_f32, out_f64, c);
    }
    return 0;
}

// O(17 floats) delta-patcher for trade offer / trade answer candidates.
// perspective_mode == 0: every row is encoded from `offer_seat`'s perspective.
// perspective_mode == 1: row c is encoded from `cand_rec[c]`'s perspective.
int fast_encode_trade_offers(
    const double* base_rows_4x1324,
    int offer_seat,
    int perspective_mode,
    const double* base_hands_4x5,
    const double* base_res_cnt_4,
    int hand_int_mask,
    int n_cands,
    const int32_t* cand_give_5,
    const int32_t* cand_get,
    const int32_t* cand_rec,
    float* out_f32,
    double* out_f64) {
    if (!base_rows_4x1324 || !base_hands_4x5 || !base_res_cnt_4
        || !cand_give_5 || !cand_get || !cand_rec) {
        return -1;
    }
    if (offer_seat < 0 || offer_seat >= N_PLAYERS
        || (perspective_mode != 0 && perspective_mode != 1)
        || n_cands <= 0) {
        return -1;
    }
    for (int c = 0; c < n_cands; ++c) {
        if (cand_get[c] < 0 || cand_get[c] >= N_RES
            || cand_rec[c] < 0 || cand_rec[c] >= N_PLAYERS
            || cand_rec[c] == offer_seat) {
            return -1;
        }
    }

    double row[TOTAL_SIZE];
    for (int c = 0; c < n_cands; ++c) {
        const int rec = cand_rec[c];
        const int get_r = cand_get[c];
        const int32_t* give = cand_give_5 + static_cast<size_t>(c) * N_RES;
        const int view_seat = (perspective_mode == 0) ? offer_seat : rec;
        std::memcpy(row, base_rows_4x1324 + static_cast<size_t>(view_seat) * TOTAL_SIZE, sizeof(row));

        const int k_offer = (offer_seat - view_seat) & 3;
        const int k_rec = (rec - view_seat) & 3;
        const int pb_offer = OFF_PLAYERS + k_offer * 27;
        const int pb_rec = OFF_PLAYERS + k_rec * 27;

        double ho_new_vec[5];
        double hr_new_vec[5];
        for (int r = 0; r < N_RES; ++r) {
            const int delta = (r == get_r ? 1 : 0) - give[r];
            ho_new_vec[r] = base_hands_4x5[offer_seat * N_RES + r] + delta;
            hr_new_vec[r] = base_hands_4x5[rec * N_RES + r] - delta;
            if (delta == 0) continue;
            row[pb_offer + 10 + r] = ho_new_vec[r] / 19.0;
            row[pb_rec + 10 + r] = hr_new_vec[r] / 19.0;

            double col[4] = {
                base_hands_4x5[r],
                base_hands_4x5[5 + r],
                base_hands_4x5[10 + r],
                base_hands_4x5[15 + r],
            };
            col[offer_seat] = ho_new_vec[r];
            col[rec] = hr_new_vec[r];
            double est = csum_f64(col, 4, hand_int_mask);
            row[G0_OWN_CARDS + 15 + r] = (est < 19.0) ? ((19.0 - est) / 19.0) : 0.0;
        }
        row[pb_offer + 9] = csum_f64(ho_new_vec, 5, ((hand_int_mask >> offer_seat) & 1) ? 31 : 0) / 19.0;
        row[pb_rec + 9] = csum_f64(hr_new_vec, 5, ((hand_int_mask >> rec) & 1) ? 31 : 0) / 19.0;

        write_row_outputs(row, out_f32, out_f64, c);
    }
    return 0;
}

}  // extern "C"
