#include "rad_metal_rt.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
int hipMalloc(void** ptr, size_t size);
int hipFree(void* ptr);
void* rad_mtl_ensure_xf16_for_xq(hipStream_t s, const void* xq, int k, int b);
}

namespace {

struct Q2uPackHost {
    int n;
    int nblk;
};

struct Q2uGatherHost {
    int n_sub;
    int start_idx;
    int row_u4;
};

struct Q2uScreenHost {
    int n_eff;
    int nblk;
    int n_tiles;
    int b;
};

struct Q2uTpSubPackHost {
    int n_sub;
    int nblk;
    int start_tile;
    int n_tiles_sub;
};

struct Q2uTpScreenHost {
    int n_eff;
    int k;
    int n_tiles;
    int b;
};

struct Q2uRescoreHost {
    int n_tiles;
    int nblk;
    int target_m;
    int has_sub_ids;
    int has_conf;
    float softcap;
    float temp;
    int top_k;
    float top_p;
    float min_p;
    uint64_t seed;
};

struct QuantQ8Host {
    int k;
    int b;
};

struct CastF16Host {
    uint64_t n;
};

struct MtlQ2uEntry {
    const uint8_t* src;
    void* q2_full;
    void* q2_sub;
    void* sub_ids_dev;
    int n;
    int k;
    int sub_cap;
    int sub_len;
    int is_tp;
};

static MtlQ2uEntry g_mtl_q2u[8] = {};
static int g_mtl_q2u_cnt = 0;
static void* g_mtl_cand_scores = nullptr;
static void* g_mtl_cand_ids = nullptr;
static void* g_mtl_tile_max = nullptr;
static void* g_mtl_tile_sum = nullptr;
static void* g_mtl_q2u_xq = nullptr;
static size_t g_mtl_q2u_xq_cap = 0;
static void* g_mtl_q2u_xh = nullptr;
static size_t g_mtl_q2u_xh_cap = 0;
static size_t g_mtl_scratch_tiles = 0;

static inline size_t mtl_q2u_rb(int nblk) {
    return ((size_t)nblk * 10u + 15u) & ~(size_t)15u;
}

static bool mtl_q2u_ensure_scratch(size_t need_tiles) {
    if (need_tiles <= g_mtl_scratch_tiles) return true;
    if (g_mtl_cand_scores) hipFree(g_mtl_cand_scores);
    if (g_mtl_cand_ids) hipFree(g_mtl_cand_ids);
    if (g_mtl_tile_max) hipFree(g_mtl_tile_max);
    if (g_mtl_tile_sum) hipFree(g_mtl_tile_sum);
    g_mtl_cand_scores = nullptr;
    g_mtl_cand_ids = nullptr;
    g_mtl_tile_max = nullptr;
    g_mtl_tile_sum = nullptr;
    g_mtl_scratch_tiles = 0;
    if (hipMalloc(&g_mtl_cand_scores, need_tiles * 2u * sizeof(float)) != 0) return false;
    if (hipMalloc(&g_mtl_cand_ids, need_tiles * 2u * sizeof(int)) != 0) return false;
    if (hipMalloc(&g_mtl_tile_max, need_tiles * sizeof(float)) != 0) return false;
    if (hipMalloc(&g_mtl_tile_sum, need_tiles * sizeof(float)) != 0) return false;
    g_mtl_scratch_tiles = need_tiles;
    return true;
}

static void* mtl_q2u_get_xh_fallback(hipStream_t s, const float* x_f32, int k_dim, int b) {
    if (!x_f32) return nullptr;
    size_t need_xh = (size_t)(b + 64) * (size_t)k_dim * 2u;
    if (need_xh > g_mtl_q2u_xh_cap) {
        if (g_mtl_q2u_xh) hipFree(g_mtl_q2u_xh);
        g_mtl_q2u_xh = nullptr;
        g_mtl_q2u_xh_cap = 0;
        if (hipMalloc(&g_mtl_q2u_xh, need_xh) != 0 || !g_mtl_q2u_xh) return nullptr;
        g_mtl_q2u_xh_cap = need_xh;
    }
    uint64_t nx = (uint64_t)b * (uint64_t)k_dim;
    CastF16Host cp{nx};
    const void* cbufs[2] = {x_f32, g_mtl_q2u_xh};
    rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &cp, sizeof(cp));
    return g_mtl_q2u_xh;
}

static MtlQ2uEntry* mtl_q2u_get(hipStream_t s, const uint8_t* src, int n, int k) {
    int want_tp = rad_mtl_has_nax() ? 1 : 0;
    for (int i = 0; i < g_mtl_q2u_cnt; ++i) {
        if (g_mtl_q2u[i].src == src && g_mtl_q2u[i].n == n && g_mtl_q2u[i].k == k && g_mtl_q2u[i].is_tp == want_tp) {
            return &g_mtl_q2u[i];
        }
    }
    int nblk = k >> 5;
    void* dst = nullptr;
    if (want_tp) {
        int n_tiles = (n + 31) / 32;
        size_t bytes = (size_t)n_tiles * (size_t)nblk * 320u;
        if (hipMalloc(&dst, bytes) != 0 || !dst) return nullptr;
        Q2uPackHost p{n, nblk};
        const void* bufs[2] = {src, dst};
        rad_mtl_dispatch(s, "mtl_nax_q8_0_to_q2u_tp", (uint32_t)n_tiles, 1, 1, 128, 1, 1, bufs, 2, &p, sizeof(p));
    } else {
        size_t bytes = (size_t)n * mtl_q2u_rb(nblk);
        if (hipMalloc(&dst, bytes) != 0 || !dst) return nullptr;
        int tpb = (nblk < 256) ? ((nblk + 31) & ~31) : 256;
        if (tpb < 32) tpb = 32;
        Q2uPackHost p{n, nblk};
        const void* bufs[2] = {src, dst};
        rad_mtl_dispatch(s, "mtl_q8_0_to_q2u", (uint32_t)n, 1, 1, (uint32_t)tpb, 1, 1, bufs, 2, &p, sizeof(p));
    }
    int slot = g_mtl_q2u_cnt;
    if (slot < 8) {
        ++g_mtl_q2u_cnt;
    } else {
        slot = 0;
        if (g_mtl_q2u[0].q2_full) hipFree(g_mtl_q2u[0].q2_full);
        if (g_mtl_q2u[0].q2_sub) hipFree(g_mtl_q2u[0].q2_sub);
        if (g_mtl_q2u[0].sub_ids_dev) hipFree(g_mtl_q2u[0].sub_ids_dev);
    }
    g_mtl_q2u[slot] = {src, dst, nullptr, nullptr, n, k, 0, 0, want_tp};
    return &g_mtl_q2u[slot];
}

}

extern "C" void rad_mtl_q2u_lm_clear() {
    for (int i = 0; i < g_mtl_q2u_cnt; ++i) {
        if (g_mtl_q2u[i].q2_full) hipFree(g_mtl_q2u[i].q2_full);
        if (g_mtl_q2u[i].q2_sub) hipFree(g_mtl_q2u[i].q2_sub);
        if (g_mtl_q2u[i].sub_ids_dev) hipFree(g_mtl_q2u[i].sub_ids_dev);
        g_mtl_q2u[i] = {};
    }
    g_mtl_q2u_cnt = 0;
    if (g_mtl_cand_scores) { hipFree(g_mtl_cand_scores); g_mtl_cand_scores = nullptr; }
    if (g_mtl_cand_ids) { hipFree(g_mtl_cand_ids); g_mtl_cand_ids = nullptr; }
    if (g_mtl_tile_max) { hipFree(g_mtl_tile_max); g_mtl_tile_max = nullptr; }
    if (g_mtl_tile_sum) { hipFree(g_mtl_tile_sum); g_mtl_tile_sum = nullptr; }
    if (g_mtl_q2u_xq) { hipFree(g_mtl_q2u_xq); g_mtl_q2u_xq = nullptr; }
    if (g_mtl_q2u_xh) { hipFree(g_mtl_q2u_xh); g_mtl_q2u_xh = nullptr; }
    g_mtl_q2u_xq_cap = 0;
    g_mtl_q2u_xh_cap = 0;
    g_mtl_scratch_tiles = 0;
}

extern "C" int rad_llm_cap_pack_f32(
    hipStream_t s, const float* src, float* dst,
    int n_embd, int n_cap, int ci, int skip, int keep)
{
    (void)s; (void)src; (void)dst; (void)n_embd; (void)n_cap; (void)ci; (void)skip; (void)keep;
    return -1;
}

extern "C" int rad_llm_cap_gather_f32(
    hipStream_t s, const float* src, float* dst,
    const int* path_host, int cap_b, int n_embd, int n_cap, int n_tok)
{
    (void)s; (void)src; (void)dst; (void)path_host; (void)cap_b; (void)n_embd; (void)n_cap; (void)n_tok;
    return -1;
}

extern "C" int rad_llm_qk_norm_rope_kv_multi(
    hipStream_t, float*, float*, const float*, const float*, const float*,
    uint16_t* const*, uint16_t* const*, const int*, const int*, const int*,
    const int*, const int*, int, int, int, int, int, int, float, float, int, float, int) { return 1; }

extern "C" int rad_llm_gdn_recur_chain_multi_roll(
    hipStream_t, const float*, const float*, const float*, const float*, const int*, const int*,
    const float*, const float*, float*, const float*, const float*, const float*,
    const float*, const float*, const float*, float* const*, float* const*, const int*, const int*,
    float*, int, int, int, int, int, int, float) { return 1; }

extern "C" int rad_llm_q2u_subset_pack(
    hipStream_t s, const uint8_t* w_exact, int n_vocab, int k_dim,
    const int* d_sub_ids, int n_sub, int start_idx)
{
    if (!w_exact || !d_sub_ids || n_vocab < 65536 || (k_dim & 31) != 0 || n_sub <= 0) return 1;
    MtlQ2uEntry* e = mtl_q2u_get(s, w_exact, n_vocab, k_dim);
    if (!e) return 1;
    int nblk = k_dim >> 5;
    if (e->is_tp) {
        if (n_sub > e->sub_cap) {
            if (e->q2_sub) hipFree(e->q2_sub);
            if (e->sub_ids_dev) hipFree(e->sub_ids_dev);
            e->q2_sub = nullptr;
            e->sub_ids_dev = nullptr;
            e->sub_cap = 0;
            int cap = (n_sub + 511) & ~511;
            int cap_tiles = (cap + 31) / 32;
            if (hipMalloc(&e->q2_sub, (size_t)cap_tiles * (size_t)nblk * 320u) != 0) return 1;
            if (hipMalloc(&e->sub_ids_dev, (size_t)cap * sizeof(int)) != 0) return 1;
            e->sub_cap = cap;
        }
        int cnt = n_sub - start_idx;
        if (cnt <= 0) return 0;
        rad_mtl_blit_copy(s, (int*)e->sub_ids_dev + start_idx, d_sub_ids + start_idx, (size_t)cnt * sizeof(int));
        int start_tile = start_idx >> 5;
        int n_tiles_sub = (n_sub + 31) >> 5;
        int tile_cnt = n_tiles_sub - start_tile;
        if (tile_cnt > 0) {
            Q2uTpSubPackHost p{n_sub, nblk, start_tile, n_tiles_sub};
            const void* bufs[3] = {e->q2_full, e->sub_ids_dev, e->q2_sub};
            rad_mtl_dispatch(s, "mtl_nax_q2u_tp_gather_subset", (uint32_t)tile_cnt, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
        }
        e->sub_len = n_sub;
        return 0;
    }
    size_t rb = mtl_q2u_rb(nblk);
    int row_u4 = (int)(rb >> 4);
    if (n_sub > e->sub_cap) {
        if (e->q2_sub) hipFree(e->q2_sub);
        if (e->sub_ids_dev) hipFree(e->sub_ids_dev);
        e->q2_sub = nullptr;
        e->sub_ids_dev = nullptr;
        e->sub_cap = 0;
        int cap = (n_sub + 511) & ~511;
        if (hipMalloc(&e->q2_sub, (size_t)cap * rb) != 0) return 1;
        if (hipMalloc(&e->sub_ids_dev, (size_t)cap * sizeof(int)) != 0) return 1;
        e->sub_cap = cap;
    }
    int cnt = n_sub - start_idx;
    if (cnt <= 0) return 0;
    rad_mtl_blit_copy(s, (int*)e->sub_ids_dev + start_idx, d_sub_ids + start_idx, (size_t)cnt * sizeof(int));
    int tpb = row_u4 < 256 ? ((row_u4 + 31) & ~31) : 256;
    if (tpb < 32) tpb = 32;
    Q2uGatherHost p{n_sub, start_idx, row_u4};
    const void* bufs[3] = {e->q2_full, e->sub_ids_dev, e->q2_sub};
    rad_mtl_dispatch(s, "mtl_q2u_gather_subset", (uint32_t)cnt, 1, 1, (uint32_t)tpb, 1, 1, bufs, 3, &p, sizeof(p));
    e->sub_len = n_sub;
    return 0;
}

extern "C" int rad_llm_lm_head_screen_sample(
    hipStream_t s, const uint8_t* w_exact, int w_fmt, const void* xq, const float* x_f32,
    int n_vocab, int k_dim, int b, int use_subset, int n_sub,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed,
    int* d_tok_out, float* d_conf_out)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_SCREEN_LM_HEAD");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    int max_b = 16;
    if (!enabled || w_fmt != 8 || n_vocab < 65536 || (k_dim & 31) != 0 || b < 0 || b > max_b) {
        return 1;
    }
    int nblk = k_dim >> 5;
    MtlQ2uEntry* e = mtl_q2u_get(s, w_exact, n_vocab, k_dim);
    if (!e || !e->q2_full) return 1;
    if (b == 0) return 0;

    const void* w_use = e->q2_full;
    const void* sub_ids = nullptr;
    int n_eff = n_vocab;
    if (use_subset != 0 && n_sub > 0) {
        if (use_subset == 2 && e->q2_sub && e->sub_ids_dev && n_sub <= e->sub_len) {
            w_use = e->q2_sub;
            sub_ids = e->sub_ids_dev;
            n_eff = n_sub;
        } else if (n_sub < n_vocab) {
            n_eff = n_sub;
        }
    }
    int n_tiles = (n_eff + 31) / 32;
    if (!mtl_q2u_ensure_scratch((size_t)b * (size_t)n_tiles)) return 1;
    int target_m = (top_k == -16) ? 256 : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? (top_k * 8 > 512 ? 512 : top_k * 8) : 256) : 128);

    if (e->is_tp) {
        if (b == 1) {
            const void* xq_use = xq;
            if (!xq_use) {
                if (!x_f32) return 1;
                size_t need_xq = (size_t)nblk * 40u;
                if (need_xq > g_mtl_q2u_xq_cap) {
                    if (g_mtl_q2u_xq) hipFree(g_mtl_q2u_xq);
                    g_mtl_q2u_xq = nullptr;
                    g_mtl_q2u_xq_cap = 0;
                    if (hipMalloc(&g_mtl_q2u_xq, need_xq) != 0 || !g_mtl_q2u_xq) return 1;
                    g_mtl_q2u_xq_cap = need_xq;
                }
                QuantQ8Host qp{k_dim, 1};
                const void* qbufs[2] = {x_f32, g_mtl_q2u_xq};
                rad_mtl_dispatch(s, "mtl_quantize_q8_1", (uint32_t)((nblk + 3) / 4), 1, 1, 128, 1, 1, qbufs, 2, &qp, sizeof(qp));
                xq_use = g_mtl_q2u_xq;
            }
            Q2uTpScreenHost sp{n_eff, k_dim, n_tiles, 1};
            const void* sbufs[6] = {w_use, xq_use, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum};
            rad_mtl_dispatch(s, "mtl_nax_q2u_tp_screen_b1", (uint32_t)n_tiles, 1, 1, 128, 1, 1, sbufs, 6, &sp, sizeof(sp));
            Q2uRescoreHost rp{
                n_tiles, nblk, target_m, sub_ids ? 1 : 0, d_conf_out ? 1 : 0,
                softcap, temp, top_k, top_p, min_p, seed
            };
            const void* rbufs[9] = {
                w_exact, xq_use, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
                sub_ids ? sub_ids : (const void*)d_tok_out,
                d_tok_out,
                d_conf_out ? (void*)d_conf_out : (void*)d_tok_out
            };
            rad_mtl_dispatch(s, "mtl_q2u_rescore_exact", 1, 1, 1, 256, 1, 1, rbufs, 9, &rp, sizeof(rp));
            return 0;
        }
        void* xh = xq ? rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b) : nullptr;
        if (!xh) xh = mtl_q2u_get_xh_fallback(s, x_f32, k_dim, b);
        if (!xh) return 1;
        Q2uTpScreenHost sp{n_eff, k_dim, n_tiles, b};
        const void* sbufs[6] = {w_use, xh, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum};
        if (b <= 4) {
            rad_mtl_dispatch(s, "mtl_nax_q2u_tp_screen_b4", (uint32_t)n_tiles, 1, 1, 128, 1, 1, sbufs, 6, &sp, sizeof(sp));
        } else {
            rad_mtl_dispatch(s, "mtl_nax_q2u_tp_screen_b16", (uint32_t)((n_tiles + 1) / 2), 1, 1, 128, 1, 1, sbufs, 6, &sp, sizeof(sp));
        }
        Q2uRescoreHost rp{
            n_tiles, nblk, target_m, sub_ids ? 1 : 0, d_conf_out ? 1 : 0,
            softcap, temp, top_k, top_p, min_p, seed
        };
        const void* rbufs[9] = {
            w_exact, xh, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
            sub_ids ? sub_ids : (const void*)d_tok_out,
            d_tok_out,
            d_conf_out ? (void*)d_conf_out : (void*)d_tok_out
        };
        rad_mtl_dispatch(s, "mtl_nax_q2u_rescore_exact_f16", (uint32_t)b, 1, 1, 256, 1, 1, rbufs, 9, &rp, sizeof(rp));
        return 0;
    }

    static const char* const kScreenNames[9] = {
        nullptr,
        "mtl_q2u_screen_topk_b1",
        "mtl_q2u_screen_topk_b2",
        "mtl_q2u_screen_topk_b3",
        "mtl_q2u_screen_topk_b4",
        "mtl_q2u_screen_topk_b5",
        "mtl_q2u_screen_topk_b6",
        "mtl_q2u_screen_topk_b7",
        "mtl_q2u_screen_topk_b8"
    };
    if (b == 1) {
        const void* xq_use = xq;
        if (!xq_use) {
            if (!x_f32) return 1;
            size_t need_xq = (size_t)nblk * 40u;
            if (need_xq > g_mtl_q2u_xq_cap) {
                if (g_mtl_q2u_xq) hipFree(g_mtl_q2u_xq);
                g_mtl_q2u_xq = nullptr;
                g_mtl_q2u_xq_cap = 0;
                if (hipMalloc(&g_mtl_q2u_xq, need_xq) != 0 || !g_mtl_q2u_xq) return 1;
                g_mtl_q2u_xq_cap = need_xq;
            }
            QuantQ8Host qp{k_dim, 1};
            const void* qbufs[2] = {x_f32, g_mtl_q2u_xq};
            rad_mtl_dispatch(s, "mtl_quantize_q8_1", (uint32_t)((nblk + 3) / 4), 1, 1, 128, 1, 1, qbufs, 2, &qp, sizeof(qp));
            xq_use = g_mtl_q2u_xq;
        }
        Q2uScreenHost sp{n_eff, nblk, n_tiles, 1};
        const void* sbufs[6] = {w_use, xq_use, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum};
        rad_mtl_dispatch(s, kScreenNames[1], (uint32_t)n_tiles, 1, 1, 256, 1, 1, sbufs, 6, &sp, sizeof(sp));
        Q2uRescoreHost rp{
            n_tiles, nblk, target_m, sub_ids ? 1 : 0, d_conf_out ? 1 : 0,
            softcap, temp, top_k, top_p, min_p, seed
        };
        const void* rbufs[9] = {
            w_exact, xq_use, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
            sub_ids ? sub_ids : (const void*)d_tok_out,
            d_tok_out,
            d_conf_out ? (void*)d_conf_out : (void*)d_tok_out
        };
        rad_mtl_dispatch(s, "mtl_q2u_rescore_exact", 1, 1, 1, 256, 1, 1, rbufs, 9, &rp, sizeof(rp));
        return 0;
    }
    if (!x_f32) return 1;
    size_t need_xq = (size_t)b * (size_t)nblk * 40u;
    if (need_xq > g_mtl_q2u_xq_cap) {
        if (g_mtl_q2u_xq) hipFree(g_mtl_q2u_xq);
        g_mtl_q2u_xq = nullptr;
        g_mtl_q2u_xq_cap = 0;
        if (hipMalloc(&g_mtl_q2u_xq, need_xq) != 0 || !g_mtl_q2u_xq) return 1;
        g_mtl_q2u_xq_cap = need_xq;
    }
    QuantQ8Host qp{k_dim, b};
    const void* qbufs[2] = {x_f32, g_mtl_q2u_xq};
    rad_mtl_dispatch(s, "mtl_quantize_q8_1", (uint32_t)((nblk + 3) / 4), (uint32_t)b, 1, 128, 1, 1, qbufs, 2, &qp, sizeof(qp));
    int out_stride = (top_k == -16) ? 16 : 1;
    for (int off = 0; off < b; off += 8) {
        int cb = (b - off > 8) ? 8 : (b - off);
        const void* xq_chunk = (const uint8_t*)g_mtl_q2u_xq + (size_t)off * (size_t)nblk * 40u;
        int* tok_chunk = d_tok_out + off * out_stride;
        float* conf_chunk = d_conf_out ? (d_conf_out + off * out_stride) : nullptr;
        Q2uScreenHost sp{n_eff, nblk, n_tiles, cb};
        const void* sbufs[6] = {w_use, xq_chunk, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum};
        rad_mtl_dispatch(s, kScreenNames[cb], (uint32_t)n_tiles, 1, 1, 256, 1, 1, sbufs, 6, &sp, sizeof(sp));
        Q2uRescoreHost rp{
            n_tiles, nblk, target_m, sub_ids ? 1 : 0, conf_chunk ? 1 : 0,
            softcap, temp, top_k, top_p, min_p,
            seed ^ ((uint64_t)off * 0x9e3779b97f4a7c15ULL)
        };
        const void* rbufs[9] = {
            w_exact, xq_chunk, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
            sub_ids ? sub_ids : (const void*)tok_chunk,
            tok_chunk,
            conf_chunk ? (void*)conf_chunk : (void*)tok_chunk
        };
        rad_mtl_dispatch(s, "mtl_q2u_rescore_exact", (uint32_t)cb, 1, 1, 256, 1, 1, rbufs, 9, &rp, sizeof(rp));
    }
    return 0;
}

extern "C" int rad_llm_bf16_suppress(int) { return 0; }
