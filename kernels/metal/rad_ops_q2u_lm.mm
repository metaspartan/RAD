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

struct Q2uFmtPackHost {
    int n;
    int nblk;
    int w_fmt;
    int pad;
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
    int has_row_err;
    int has_draft_toks;
    int vocab_n;
    int pad;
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
    void* row_err;
    int n;
    int k;
    int sub_cap;
    int sub_len;
    int is_tp;
    int w_fmt;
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

static bool mtl_q2u_ensure_scratch(hipStream_t s, size_t need_tiles) {
    if (need_tiles <= g_mtl_scratch_tiles) return true;
    if (g_mtl_cand_scores || g_mtl_cand_ids || g_mtl_tile_max || g_mtl_tile_sum) rad_mtl_sync(s);
    if (g_mtl_cand_scores) hipFree(g_mtl_cand_scores);
    if (g_mtl_cand_ids) hipFree(g_mtl_cand_ids);
    if (g_mtl_tile_max) hipFree(g_mtl_tile_max);
    if (g_mtl_tile_sum) hipFree(g_mtl_tile_sum);
    g_mtl_cand_scores = nullptr;
    g_mtl_cand_ids = nullptr;
    g_mtl_tile_max = nullptr;
    g_mtl_tile_sum = nullptr;
    g_mtl_scratch_tiles = 0;
    size_t alloc_tiles = need_tiles < (64u * 8192u) ? (64u * 8192u) : need_tiles;
    if (hipMalloc(&g_mtl_cand_scores, alloc_tiles * 2u * sizeof(float)) != 0) return false;
    if (hipMalloc(&g_mtl_cand_ids, alloc_tiles * 2u * sizeof(int)) != 0) return false;
    if (hipMalloc(&g_mtl_tile_max, alloc_tiles * sizeof(float)) != 0) return false;
    if (hipMalloc(&g_mtl_tile_sum, alloc_tiles * sizeof(float)) != 0) return false;
    g_mtl_scratch_tiles = alloc_tiles;
    return true;
}

static void* mtl_q2u_get_xh_fallback(hipStream_t s, const float* x_f32, int k_dim, int b) {
    if (!x_f32) return nullptr;
    size_t need_xh = (size_t)(b + 64) * (size_t)k_dim * 2u;
    if (need_xh > g_mtl_q2u_xh_cap) {
        if (g_mtl_q2u_xh) {
            rad_mtl_sync(s);
            hipFree(g_mtl_q2u_xh);
        }
        g_mtl_q2u_xh = nullptr;
        g_mtl_q2u_xh_cap = 0;
        size_t alloc_xh = (size_t)128u * (size_t)k_dim * 2u;
        if (alloc_xh < need_xh) alloc_xh = need_xh;
        if (hipMalloc(&g_mtl_q2u_xh, alloc_xh) != 0 || !g_mtl_q2u_xh) return nullptr;
        g_mtl_q2u_xh_cap = alloc_xh;
    }
    uint64_t nx = (uint64_t)b * (uint64_t)k_dim;
    CastF16Host cp{nx};
    const void* cbufs[2] = {x_f32, g_mtl_q2u_xh};
    rad_mtl_dispatch(s, "mtl_nax_f32_to_f16", (uint32_t)((nx + 1023u) / 1024u), 1, 1, 256, 1, 1, cbufs, 2, &cp, sizeof(cp));
    return g_mtl_q2u_xh;
}

static MtlQ2uEntry* mtl_q2u_get(hipStream_t s, const uint8_t* src, int n, int k, int w_fmt = 8) {
    int want_tp = rad_mtl_has_nax() ? 1 : 0;
    if (w_fmt != 8 && !want_tp) return nullptr;
    for (int i = 0; i < g_mtl_q2u_cnt; ++i) {
        if (g_mtl_q2u[i].src == src && g_mtl_q2u[i].n == n && g_mtl_q2u[i].k == k && g_mtl_q2u[i].is_tp == want_tp && g_mtl_q2u[i].w_fmt == w_fmt) {
            return &g_mtl_q2u[i];
        }
    }
    int nblk = k >> 5;
    void* dst = nullptr;
    void* rerr = nullptr;
    if (hipMalloc(&rerr, (size_t)(n + 1) * sizeof(float)) != 0 || !rerr) return nullptr;
    rad_mtl_blit_zero(s, rerr, (size_t)(n + 1) * sizeof(float));
    if (want_tp) {
        int n_tiles = (n + 31) / 32;
        size_t bytes = (size_t)n_tiles * (size_t)nblk * 320u;
        if (hipMalloc(&dst, bytes) != 0 || !dst) {
            hipFree(rerr);
            return nullptr;
        }
        const void* bufs[3] = {src, dst, rerr};
        if (w_fmt == 8) {
            Q2uPackHost p{n, nblk};
            rad_mtl_dispatch(s, "mtl_nax_q8_0_to_q2u_tp", (uint32_t)n_tiles, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
        } else {
            Q2uFmtPackHost p{n, nblk, w_fmt, 0};
            rad_mtl_dispatch(s, "mtl_nax_fmt_to_q2u_tp", (uint32_t)n_tiles, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
        }
    } else {
        size_t bytes = (size_t)n * mtl_q2u_rb(nblk);
        if (hipMalloc(&dst, bytes) != 0 || !dst) {
            hipFree(rerr);
            return nullptr;
        }
        int tpb = (nblk < 256) ? ((nblk + 31) & ~31) : 256;
        if (tpb < 32) tpb = 32;
        Q2uPackHost p{n, nblk};
        const void* bufs[3] = {src, dst, rerr};
        rad_mtl_dispatch(s, "mtl_q8_0_to_q2u", (uint32_t)n, 1, 1, (uint32_t)tpb, 1, 1, bufs, 3, &p, sizeof(p));
    }
    int slot = g_mtl_q2u_cnt;
    if (slot < 8) {
        ++g_mtl_q2u_cnt;
    } else {
        slot = 0;
        if (g_mtl_q2u[0].q2_full) hipFree(g_mtl_q2u[0].q2_full);
        if (g_mtl_q2u[0].q2_sub) hipFree(g_mtl_q2u[0].q2_sub);
        if (g_mtl_q2u[0].sub_ids_dev) hipFree(g_mtl_q2u[0].sub_ids_dev);
        if (g_mtl_q2u[0].row_err) hipFree(g_mtl_q2u[0].row_err);
    }
    g_mtl_q2u[slot] = {src, dst, nullptr, nullptr, rerr, n, k, 0, 0, want_tp, w_fmt};
    return &g_mtl_q2u[slot];
}

}

extern "C" void rad_mtl_q2u_lm_clear() {
    for (int i = 0; i < g_mtl_q2u_cnt; ++i) {
        if (g_mtl_q2u[i].q2_full) hipFree(g_mtl_q2u[i].q2_full);
        if (g_mtl_q2u[i].q2_sub) hipFree(g_mtl_q2u[i].q2_sub);
        if (g_mtl_q2u[i].sub_ids_dev) hipFree(g_mtl_q2u[i].sub_ids_dev);
        if (g_mtl_q2u[i].row_err) hipFree(g_mtl_q2u[i].row_err);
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

struct MtlCapPackHost {
    int n_embd;
    int n_cap;
    int ci;
    int skip;
    int keep;
};

struct MtlCapGatherHost {
    int16_t idx[64];
    int cap_b;
    int n_embd;
    int n_cap;
    int n_tok;
};

extern "C" int rad_llm_cap_pack_f32(
    hipStream_t s, const float* src, float* dst,
    int n_embd, int n_cap, int ci, int skip, int keep)
{
    if (!src || !dst || n_embd <= 0 || (n_embd & 3) != 0 || n_cap <= 0 || ci < 0 || ci >= n_cap || keep <= 0) return 1;
    int n4 = n_embd >> 2;
    MtlCapPackHost p{n_embd, n_cap, ci, skip, keep};
    const void* bufs[2] = {src, dst};
    rad_mtl_dispatch(s, "mtl_llm_cap_pack_f32", (uint32_t)((n4 + 255) / 256), (uint32_t)keep, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

extern "C" int rad_llm_cap_gather_f32(
    hipStream_t s, const float* src, float* dst,
    const int* path_host, int cap_b, int n_embd, int n_cap, int n_tok)
{
    if (!src || !dst || !path_host || n_embd <= 0 || (n_embd & 3) != 0 || n_cap <= 0 || n_tok <= 0) return 1;
    int n4 = n_embd >> 2;
    for (int off = 0; off < n_tok; off += 64) {
        int take = (n_tok - off > 64) ? 64 : (n_tok - off);
        MtlCapGatherHost p{};
        for (int i = 0; i < take; ++i) p.idx[i] = (int16_t)path_host[off + i];
        p.cap_b = cap_b;
        p.n_embd = n_embd;
        p.n_cap = n_cap;
        p.n_tok = take;
        float* dst_chunk = dst + (size_t)off * (size_t)n_cap * (size_t)n_embd;
        const void* bufs[2] = {src, dst_chunk};
        rad_mtl_dispatch(s, "mtl_llm_cap_gather_f32", (uint32_t)((n4 + 255) / 256), (uint32_t)n_cap, (uint32_t)take, 256, 1, 1, bufs, 2, &p, sizeof(p));
    }
    return 0;
}

struct MtlKvMulti8Host {
    int off[8];
    int len[8];
    int cap[8];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int rope_dim;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int store_kv;
    int has_q_norm;
    int has_k_norm;
};

struct MtlGdnMulti8Host {
    int off[8];
    int len[8];
    int nb;
    int u_base;
    int conv_dim;
    int d_conv;
    int n_k_heads;
    int n_v_heads;
    int has_prev;
    int state_f16;
    float eps;
};

static inline int q2u_mtl_gdn_state_f16() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_GDN_STATE_F16");
        v = (ev && ev[0] == '0') ? 0 : 1;
    }
    return v;
}

struct MtlGqaTreeMulti8Host {
    int off[8];
    int len[8];
    int pos0[8];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
    int use_dpos;
};

struct MtlGqaAll128Host {
    uint64_t kc[128];
    uint64_t vc[128];
    int pos0[128];
    uint16_t off[128];
    uint16_t len[128];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
    int use_dpos;
};

struct GqaMultiQBlkDescHost {
    uint64_t kc;
    uint64_t vc;
    int q_off;
    int t_blk;
    int seq_len;
    int pos0;
};

struct NaxGqaMultiParamsHost {
    int n_head;
    int n_head_kv;
    int n_blks;
    int b_pad;
};

struct NaxGqaPackQHost {
    int b_cnt;
    int b_pad;
    int n_head;
    int n_head_kv;
};

static void* g_gqa_multi_ring[64] = {};
static size_t g_gqa_multi_ring_cap[64] = {};
static uint32_t g_gqa_multi_ring_idx = 0;
static void* g_gqa_multi_qh = nullptr;
static size_t g_gqa_multi_qh_cap = 0;

extern "C" int rad_llm_gqa_tree_dpos_multi(
    hipStream_t s, const float* q, const uint16_t* const* kc_ptrs, const uint16_t* const* vc_ptrs,
    const int* offsets, const int* lengths, const int* pos0s, const uint64_t* d_tree_anc,
    float* out, const int* d_kv_pos, int n_users, int max_ku, int n_head, int n_head_kv,
    int dh, int swa_window, float softcap, int use_dpos)
{
    if (n_users <= 0 || n_users > 256 || max_ku <= 0 || dh <= 0 || dh > 256 || n_head_kv <= 0) return 1;
    static int no_gqa_multi = -1;
    if (no_gqa_multi < 0) {
        const char* e = getenv("RAD_NO_GQA_MULTI");
        no_gqa_multi = (e && e[0] == '1') ? 1 : 0;
    }
    if (!no_gqa_multi && use_dpos == 2 && n_users >= 2 && dh == 256 && n_head == n_head_kv * 8 && swa_window == 0 && softcap == 0.0f && max_ku >= 16 && rad_mtl_has_nax()) {
        int tot_blks = 0;
        int tot_toks = 0;
        for (int u = 0; u < n_users; ++u) {
            tot_blks += (lengths[u] + 7) >> 3;
            int end_u = offsets[u] + lengths[u];
            if (end_u > tot_toks) tot_toks = end_u;
        }
        int b_pad = (tot_toks + 15) & ~7;
        size_t need_qh = (size_t)n_head * (size_t)b_pad * 256u * 2u;
        if (need_qh > g_gqa_multi_qh_cap) {
            if (g_gqa_multi_qh) hipFree(g_gqa_multi_qh);
            if (hipMalloc(&g_gqa_multi_qh, need_qh) == 0 && g_gqa_multi_qh) {
                g_gqa_multi_qh_cap = need_qh;
            } else {
                g_gqa_multi_qh = nullptr;
                g_gqa_multi_qh_cap = 0;
            }
        }
        if (tot_blks > 0 && g_gqa_multi_qh) {
            uint64_t kc_addrs[256], vc_addrs[256];
            rad_mtl_fill_gpu_addrs((const void* const*)kc_ptrs, kc_addrs, n_users);
            rad_mtl_fill_gpu_addrs((const void* const*)vc_ptrs, vc_addrs, n_users);
            uint32_t slot = (g_gqa_multi_ring_idx++) & 63u;
            size_t need = (size_t)tot_blks * sizeof(GqaMultiQBlkDescHost);
            if (need > g_gqa_multi_ring_cap[slot]) {
                if (g_gqa_multi_ring[slot]) hipFree(g_gqa_multi_ring[slot]);
                size_t alloc = need < 65536u ? 65536u : need;
                if (hipMalloc(&g_gqa_multi_ring[slot], alloc) == 0 && g_gqa_multi_ring[slot]) {
                    g_gqa_multi_ring_cap[slot] = alloc;
                } else {
                    g_gqa_multi_ring[slot] = nullptr;
                    g_gqa_multi_ring_cap[slot] = 0;
                }
            }
            if (g_gqa_multi_ring[slot]) {
                NaxGqaPackQHost pq{tot_toks, b_pad, n_head, n_head_kv};
                const void* pbufs[2] = {q, g_gqa_multi_qh};
                rad_mtl_dispatch(s, "mtl_nax_qsa_pack_q_f16", (uint32_t)b_pad, (uint32_t)n_head, 1, 64, 1, 1, pbufs, 2, &pq, sizeof(pq));
                GqaMultiQBlkDescHost* dst = reinterpret_cast<GqaMultiQBlkDescHost*>(g_gqa_multi_ring[slot]);
                int bi = 0;
                const void* res[512];
                for (int u = 0; u < n_users; ++u) {
                    res[u] = kc_ptrs[u];
                    res[n_users + u] = vc_ptrs[u];
                    int lu = lengths[u];
                    for (int tb = 0; tb < lu; tb += 8) {
                        dst[bi++] = GqaMultiQBlkDescHost{kc_addrs[u], vc_addrs[u], offsets[u], tb, lu, pos0s[u]};
                    }
                }
                NaxGqaMultiParamsHost np{n_head, n_head_kv, tot_blks, b_pad};
                const void* bufs[3] = {g_gqa_multi_qh, g_gqa_multi_ring[slot], out};
                rad_mtl_dispatch_res(
                    s, "mtl_nax_gqa8_dh256_prefill_multi",
                    (uint32_t)n_head_kv, (uint32_t)tot_blks, 1,
                    256, 1, 1,
                    bufs, 3, &np, sizeof(np),
                    res, n_users * 2, 0
                );
                return 0;
            }
        }
    }
    int gqa = n_head / n_head_kv;
    uint32_t gy = (uint32_t)((gqa * max_ku + 15) / 16);
    if (n_users >= 2) {
        const void* bufs[4] = {
            q,
            d_tree_anc ? (const void*)d_tree_anc : (const void*)q,
            out,
            d_kv_pos ? (const void*)d_kv_pos : (const void*)q
        };
        const void* res[256];
        for (int u0 = 0; u0 < n_users; u0 += 128) {
            int nb = (n_users - u0 > 128) ? 128 : (n_users - u0);
            MtlGqaAll128Host p{};
            p.nb = nb;
            p.n_head = n_head;
            p.n_head_kv = n_head_kv;
            p.dh = dh;
            p.swa_window = swa_window;
            p.softcap = softcap;
            p.has_anc = d_tree_anc ? 1 : 0;
            p.use_dpos = (use_dpos == 2) ? 2 : ((use_dpos && d_kv_pos) ? 1 : 0);
            rad_mtl_fill_gpu_addrs((const void* const*)(kc_ptrs + u0), p.kc, nb);
            rad_mtl_fill_gpu_addrs((const void* const*)(vc_ptrs + u0), p.vc, nb);
            for (int i = 0; i < nb; ++i) {
                p.pos0[i] = pos0s[u0 + i];
                p.off[i] = (uint16_t)offsets[u0 + i];
                p.len[i] = (uint16_t)lengths[u0 + i];
                res[i] = kc_ptrs[u0 + i];
                res[nb + i] = vc_ptrs[u0 + i];
            }
            rad_mtl_dispatch_res(
                s, "mtl_llm_gqa_tree_dpos_all128",
                (uint32_t)n_head_kv, gy, (uint32_t)nb,
                256, 1, 1,
                bufs, 4, &p, sizeof(p),
                res, nb * 2, 0
            );
        }
        return 0;
    }
    for (int u0 = 0; u0 < n_users; u0 += 8) {
        int nb = (n_users - u0 > 8) ? 8 : (n_users - u0);
        MtlGqaTreeMulti8Host p{};
        p.nb = nb;
        p.n_head = n_head;
        p.n_head_kv = n_head_kv;
        p.dh = dh;
        p.swa_window = swa_window;
        p.softcap = softcap;
        p.has_anc = d_tree_anc ? 1 : 0;
        p.use_dpos = (use_dpos && d_kv_pos) ? 1 : 0;
        const void* bufs[20];
        bufs[0] = q;
        bufs[1] = d_tree_anc ? (const void*)d_tree_anc : (const void*)q;
        bufs[2] = out;
        bufs[3] = d_kv_pos ? (const void*)d_kv_pos : (const void*)q;
        for (int i = 0; i < 8; ++i) {
            int ui = u0 + ((i < nb) ? i : 0);
            p.off[i] = (i < nb) ? offsets[ui] : 0;
            p.len[i] = (i < nb) ? lengths[ui] : 0;
            p.pos0[i] = (i < nb) ? pos0s[ui] : 0;
            bufs[4 + i] = kc_ptrs[ui];
            bufs[12 + i] = vc_ptrs[ui];
        }
        rad_mtl_dispatch(s, "mtl_llm_gqa_tree_dpos_multi8", (uint32_t)n_head_kv, gy, (uint32_t)nb, 256, 1, 1, bufs, 20, &p, sizeof(p));
    }
    return 0;
}

struct MtlKvAll128Host {
    uint64_t kc[128];
    uint64_t vc[128];
    int cap[128];
    uint16_t off[128];
    uint16_t len[128];
    int nb;
    int n_head;
    int n_head_kv;
    int dh;
    int rope_dim;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int store_kv;
    int has_q_norm;
    int has_k_norm;
};

extern "C" int rad_llm_qk_norm_rope_kv_multi(
    hipStream_t s, float* q, float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
    uint16_t* const* kc_ptrs, uint16_t* const* vc_ptrs, const int* offsets, const int* lengths, const int* cap_ctxs,
    const int* d_pos, const int* d_kv_pos, int n_users, int max_ku, int n_head, int n_head_kv, int dh,
    int rope_dim, float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    if (n_users <= 0 || n_users > 256 || max_ku <= 0 || dh > 256) return 1;
    if (n_users >= 2) {
        const void* bufs[7] = {
            q, k, v,
            q_norm_w ? (const void*)q_norm_w : (const void*)q,
            k_norm_w ? (const void*)k_norm_w : (const void*)k,
            d_pos, d_kv_pos
        };
        const void* res[256];
        for (int u0 = 0; u0 < n_users; u0 += 128) {
            int nb = (n_users - u0 > 128) ? 128 : (n_users - u0);
            MtlKvAll128Host p{};
            p.nb = nb;
            p.n_head = n_head;
            p.n_head_kv = n_head_kv;
            p.dh = dh;
            p.rope_dim = rope_dim;
            p.rope_theta = rope_theta;
            p.eps = eps;
            p.neox = neox;
            p.norm_offset = norm_offset;
            p.store_kv = store_kv;
            p.has_q_norm = q_norm_w ? 1 : 0;
            p.has_k_norm = k_norm_w ? 1 : 0;
            const void* ktmp[128];
            const void* vtmp[128];
            int nr = 0;
            for (int i = 0; i < nb; ++i) {
                int ui = u0 + i;
                p.off[i] = (uint16_t)offsets[ui];
                p.len[i] = (uint16_t)lengths[ui];
                p.cap[i] = cap_ctxs[ui];
                const void* kp = (kc_ptrs && kc_ptrs[ui]) ? (const void*)kc_ptrs[ui] : (const void*)k;
                const void* vp = (vc_ptrs && vc_ptrs[ui]) ? (const void*)vc_ptrs[ui] : (const void*)v;
                ktmp[i] = kp;
                vtmp[i] = vp;
                if (store_kv && kc_ptrs && kc_ptrs[ui]) res[nr++] = kp;
                if (store_kv && vc_ptrs && vc_ptrs[ui]) res[nr++] = vp;
            }
            rad_mtl_fill_gpu_addrs(ktmp, p.kc, nb);
            rad_mtl_fill_gpu_addrs(vtmp, p.vc, nb);
            rad_mtl_dispatch_res(
                s, "mtl_llm_qk_norm_rope_kv_all128",
                (uint32_t)(n_head + n_head_kv), (uint32_t)max_ku, (uint32_t)nb,
                32, 1, 1,
                bufs, 7, &p, sizeof(p),
                res, nr, 1
            );
        }
        return 0;
    }
    for (int u0 = 0; u0 < n_users; u0 += 8) {
        int nb = (n_users - u0 > 8) ? 8 : (n_users - u0);
        MtlKvMulti8Host p{};
        p.nb = nb;
        p.n_head = n_head;
        p.n_head_kv = n_head_kv;
        p.dh = dh;
        p.rope_dim = rope_dim;
        p.rope_theta = rope_theta;
        p.eps = eps;
        p.neox = neox;
        p.norm_offset = norm_offset;
        p.store_kv = store_kv;
        p.has_q_norm = q_norm_w ? 1 : 0;
        p.has_k_norm = k_norm_w ? 1 : 0;
        const void* bufs[23];
        bufs[0] = q;
        bufs[1] = k;
        bufs[2] = v;
        bufs[3] = q_norm_w ? (const void*)q_norm_w : (const void*)q;
        bufs[4] = k_norm_w ? (const void*)k_norm_w : (const void*)k;
        bufs[5] = d_pos;
        bufs[6] = d_kv_pos;
        for (int i = 0; i < 8; ++i) {
            int ui = u0 + ((i < nb) ? i : 0);
            p.off[i] = (i < nb) ? offsets[ui] : 0;
            p.len[i] = (i < nb) ? lengths[ui] : 0;
            p.cap[i] = (i < nb) ? cap_ctxs[ui] : 0;
            bufs[7 + i] = (kc_ptrs && kc_ptrs[ui]) ? (const void*)kc_ptrs[ui] : (const void*)k;
            bufs[15 + i] = (vc_ptrs && vc_ptrs[ui]) ? (const void*)vc_ptrs[ui] : (const void*)v;
        }
        rad_mtl_dispatch(s, "mtl_llm_qk_norm_rope_kv_multi8", (uint32_t)(n_head + n_head_kv), (uint32_t)max_ku, (uint32_t)nb, 32, 1, 1, bufs, 23, &p, sizeof(p));
    }
    return 0;
}

struct MtlGdnAllHost {
    uint64_t ptrs[256];
    uint16_t off[256];
    uint16_t len[256];
    int n_users;
    int conv_dim;
    int d_conv;
    int n_k_heads;
    int n_v_heads;
    int has_prev;
    int state_f16;
    float eps;
};

struct GdnMultiChunkDescHost {
    int t0;
    int ct;
    int u_t0;
    int u_len;
};

struct GdnMultiUserDescHost {
    uint64_t ssm_ptr;
    int t0;
    int len;
    int c0;
    int n_chunks;
};

struct NaxGdnMultiChunkParamsHost {
    int n_k_heads;
    int n_v_heads;
    int total_chunks;
    int n_users;
    float eps;
    int pad;
};

struct MtlGdnSaveConvHost {
    uint64_t ptrs[256];
    uint16_t off[256];
    uint16_t len[256];
    int n_users;
    int conv_dim;
};

extern "C" int rad_mtl_alloc_pre_i8(const float* f32_tag, int k, int b, void** out_xi8, void** out_sx);
extern "C" int rad_mtl_prefill_i8_enabled(void);
extern "C" int rad_mtl_has_tp_q4(void);
extern "C" int rad_mtl_is_tp_q4(const void* w);
extern "C" int rad_mtl_consume_f16_out(const void* ptr);
extern "C" void* rad_mtl_alloc_xf16_for_f32(const void* xq_tag, const void* f32_tag, int k, int b);

struct RadLlmGdnNormHost {
    int n_k_heads;
    int n_v_heads;
    int head_dim;
    int B;
    float eps;
};

struct NaxGdnChunkSingleHost {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
};

struct NaxGdnVerifySingleHost {
    int n_k_heads;
    int n_v_heads;
    int b_cnt;
    int n_chunks;
    float eps;
    int write_state;
    int init_zero;
    int out_f16;
};

struct NaxGdnDprevHost {
    int n_k_heads;
    int n_v_heads;
    int max_chunks;
    float eps;
};

struct MtlGdnCommitConvQkHost {
    int conv_dim;
    int qk_dim;
};

struct MtlGdnFusedB16Host {
    int off;
    int len;
    int conv_dim;
    int n_k_heads;
    int n_v_heads;
    int has_prev;
    int state_f16;
    float eps;
};

struct MtpFuseNormHost {
    int n_embd;
    int hc_mult;
    int b;
    int grouped_hnorm;
    float eps;
    float norm_offset;
};

struct MtpFuseFcHost {
    int n_embd;
    int hc_mult;
    int b;
    int nblk;
};

struct GdnLayerKu {
    const void* ssm;
    int last_ku;
};

static void* g_gdn_multi_chunk_buf = nullptr;
static size_t g_gdn_multi_chunk_cap = 0;
static void* g_gdn_multi_desc_ring[64] = {};
static size_t g_gdn_multi_desc_cap[64] = {};
static uint32_t g_gdn_multi_desc_idx = 0;
static GdnLayerKu g_gdn_layer_ku[128] = {};
static int g_gdn_layer_ku_cnt = 0;

static int gdn_get_last_ku(const void* ssm) {
    for (int i = 0; i < g_gdn_layer_ku_cnt; ++i) {
        if (g_gdn_layer_ku[i].ssm == ssm) return g_gdn_layer_ku[i].last_ku;
    }
    return 0;
}

static void gdn_set_last_ku(const void* ssm, int ku) {
    for (int i = 0; i < g_gdn_layer_ku_cnt; ++i) {
        if (g_gdn_layer_ku[i].ssm == ssm) {
            g_gdn_layer_ku[i].last_ku = ku;
            return;
        }
    }
    int slot = (g_gdn_layer_ku_cnt < 128) ? g_gdn_layer_ku_cnt++ : 0;
    g_gdn_layer_ku[slot] = {ssm, ku};
}

static bool ensure_gdn_chunk_ws(hipStream_t s, size_t need_ws) {
    if (need_ws <= g_gdn_multi_chunk_cap && g_gdn_multi_chunk_buf) return true;
    size_t alloc_ws = need_ws < (16u * 1024u * 1024u) ? (16u * 1024u * 1024u) : need_ws;
    if (g_gdn_multi_chunk_buf) {
        rad_mtl_sync(s);
        hipFree(g_gdn_multi_chunk_buf);
    }
    if (hipMalloc(&g_gdn_multi_chunk_buf, alloc_ws) == 0 && g_gdn_multi_chunk_buf) {
        g_gdn_multi_chunk_cap = alloc_ws;
        return true;
    }
    g_gdn_multi_chunk_buf = nullptr;
    g_gdn_multi_chunk_cap = 0;
    return false;
}

extern "C" int rad_llm_mtp_fuse_fc_hc(
    hipStream_t s, const float* emb_f32, const float* hid_f32,
    const float* norm_emb_w, const float* norm_hid_w,
    const uint8_t* w_fe, const uint8_t* w_fh,
    void* xq_emb, void* xq_hid, float* streams_out,
    int n_embd, int hc_mult, int b, int w_fmt, int grouped_hnorm,
    float eps, float norm_offset)
{
    if (!emb_f32 || !hid_f32 || !norm_emb_w || !norm_hid_w || !w_fe || !w_fh || !xq_emb || !xq_hid || !streams_out) return 1;
    if (hc_mult != 4 || b <= 0 || b > 16 || n_embd <= 0 || (n_embd & 31) != 0) return 1;
    if (w_fmt != 2 && w_fmt != 8) return 1;
    int tp_e = (w_fmt == 2) ? rad_mtl_is_tp_q4(w_fe) : 0;
    int tp_h = (w_fmt == 2) ? rad_mtl_is_tp_q4(w_fh) : 0;
    if (tp_e != tp_h) return 1;
    MtpFuseNormHost np{n_embd, hc_mult, b, grouped_hnorm, eps, norm_offset};
    const void* nbufs[6] = {emb_f32, hid_f32, norm_emb_w, norm_hid_w, xq_emb, xq_hid};
    rad_mtl_dispatch(s, "mtl_llm_mtp_dual_norm_q8", 2, (uint32_t)b, 1, 256, 1, 1, nbufs, 6, &np, sizeof(np));
    MtpFuseFcHost fp{n_embd, hc_mult, b, n_embd >> 5};
    const void* fbufs[5] = {w_fe, w_fh, xq_emb, xq_hid, streams_out};
    if (w_fmt == 2 && tp_e != 0) {
        rad_mtl_dispatch(s, "mtl_llm_mtp_fused_fc_hc_inject_q4_tp", (uint32_t)((n_embd + 31) / 32), (uint32_t)b, 1, 128, 1, 1, fbufs, 5, &fp, sizeof(fp));
    } else if (w_fmt == 2) {
        rad_mtl_dispatch(s, "mtl_llm_mtp_fused_fc_hc_inject_q4_soa", (uint32_t)((n_embd + 7) / 8), (uint32_t)b, 1, 256, 1, 1, fbufs, 5, &fp, sizeof(fp));
    } else {
        rad_mtl_dispatch(s, "mtl_llm_mtp_fused_fc_hc_inject_q8", (uint32_t)((n_embd + 7) / 8), (uint32_t)b, 1, 256, 1, 1, fbufs, 5, &fp, sizeof(fp));
    }
    return 0;
}

extern "C" int rad_llm_gdn_recur_chain_multi_roll(
    hipStream_t s, const float* prev_qkv_raw, const float* prev_qkv_conv, const float* prev_alpha, const float* prev_beta,
    const int* d_prev_offs, const int* d_prev_accs, const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* lengths,
    float* out, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    int commit_in_place = (d_conv == -4 || d_conv == -5) ? 1 : 0;
    int eff_d_conv = commit_in_place ? 4 : d_conv;
    int out_f16 = (head_dim == -128) ? 1 : 0;
    int eff_hd = out_f16 ? 128 : head_dim;
    if (eff_hd != 128 || eff_d_conv != 4 || n_users <= 0 || n_users > 256) return 1;
    if (out_f16 && (n_users >= 2 || !rad_mtl_has_nax())) return 1;
    int has_prev = (d_conv == -5) ? -2 : (commit_in_place ? -1 : ((prev_qkv_raw && prev_qkv_conv && prev_alpha && prev_beta && d_prev_offs && d_prev_accs) ? 1 : 0));
    int sf16 = q2u_mtl_gdn_state_f16();
    int max_ku = 0;
    int max_off = 0;
    int tot_toks = 0;
    int tot_chunks = 0;
    for (int u = 0; u < n_users; ++u) {
        if (lengths[u] > max_ku) max_ku = lengths[u];
        if (offsets[u] > max_off) max_off = offsets[u];
        int end_u = offsets[u] + lengths[u];
        if (end_u > tot_toks) tot_toks = end_u;
        tot_chunks += (lengths[u] + 31) >> 5;
    }
    static int no_gdn_multi = -1;
    if (no_gdn_multi < 0) {
        const char* e = getenv("RAD_NO_GDN_MULTI");
        no_gdn_multi = (e && e[0] == '1') ? 1 : 0;
    }
    if (!no_gdn_multi && d_conv == -5 && n_users >= 2 && max_ku >= 24 && max_off < 65535 && max_ku < 65535 && tot_chunks > 0 && rad_mtl_has_nax()) {
        size_t nhc = (size_t)n_v_heads * (size_t)tot_chunks;
        size_t sz_mat = ((nhc * 4096u * 2u) + 255u) & ~255u;
        size_t sz_m = ((nhc * 1024u * 2u) + 255u) & ~255u;
        size_t sz_dec = ((nhc * 4u) + 255u) & ~255u;
        size_t need_ws = sz_mat * 4u + sz_m + sz_dec;
        if (need_ws > g_gdn_multi_chunk_cap) {
            if (g_gdn_multi_chunk_buf) hipFree(g_gdn_multi_chunk_buf);
            if (hipMalloc(&g_gdn_multi_chunk_buf, need_ws) == 0 && g_gdn_multi_chunk_buf) {
                g_gdn_multi_chunk_cap = need_ws;
            } else {
                g_gdn_multi_chunk_buf = nullptr;
                g_gdn_multi_chunk_cap = 0;
            }
        }
        uint32_t slot = (g_gdn_multi_desc_idx++) & 63u;
        size_t sz_cd = ((size_t)tot_chunks * sizeof(GdnMultiChunkDescHost) + 255u) & ~255u;
        size_t sz_ud = ((size_t)n_users * sizeof(GdnMultiUserDescHost) + 255u) & ~255u;
        size_t need_d = sz_cd + sz_ud;
        if (need_d > g_gdn_multi_desc_cap[slot]) {
            if (g_gdn_multi_desc_ring[slot]) hipFree(g_gdn_multi_desc_ring[slot]);
            size_t alloc = need_d < 65536u ? 65536u : need_d;
            if (hipMalloc(&g_gdn_multi_desc_ring[slot], alloc) == 0 && g_gdn_multi_desc_ring[slot]) {
                g_gdn_multi_desc_cap[slot] = alloc;
            } else {
                g_gdn_multi_desc_ring[slot] = nullptr;
                g_gdn_multi_desc_cap[slot] = 0;
            }
        }
        if (g_gdn_multi_chunk_buf && g_gdn_multi_desc_ring[slot]) {
            uint64_t ssm_addrs[256];
            rad_mtl_fill_gpu_addrs((const void* const*)ssm_ptrs, ssm_addrs, n_users);
            uint8_t* dbase = reinterpret_cast<uint8_t*>(g_gdn_multi_desc_ring[slot]);
            GdnMultiChunkDescHost* cd = reinterpret_cast<GdnMultiChunkDescHost*>(dbase);
            GdnMultiUserDescHost* ud = reinterpret_cast<GdnMultiUserDescHost*>(dbase + sz_cd);
            int ci = 0;
            MtlGdnSaveConvHost sc{};
            sc.n_users = n_users;
            sc.conv_dim = conv_dim;
            rad_mtl_fill_gpu_addrs((const void* const*)conv_ptrs, sc.ptrs, n_users);
            for (int u = 0; u < n_users; ++u) {
                int lu = lengths[u];
                int ou = offsets[u];
                int ncu = (lu + 31) >> 5;
                ud[u] = GdnMultiUserDescHost{ssm_addrs[u], ou, lu, ci, ncu};
                sc.off[u] = (uint16_t)ou;
                sc.len[u] = (uint16_t)lu;
                for (int lc = 0; lc < ncu; ++lc) {
                    int t0 = ou + lc * 32;
                    int ct = (lu - lc * 32 > 32) ? 32 : (lu - lc * 32);
                    cd[ci++] = GdnMultiChunkDescHost{t0, ct, ou, lu};
                }
            }
            int qkv_f16 = rad_mtl_consume_f16_out(qkv_raw);
            int z_f16 = rad_mtl_consume_f16_out(z);
            int use_out_f16 = (rad_mtl_prefill_i8_enabled() && tot_toks >= 512 && n_v_heads == 32 && head_dim == 128 && rad_mtl_has_tp_q4()) ? 1 : 0;
            const void* scbufs[1] = {qkv_raw};
            rad_mtl_dispatch_res(
                s, qkv_f16 ? "mtl_llm_gdn_save_conv_all256_f16" : "mtl_llm_gdn_save_conv_all256",
                (uint32_t)((conv_dim + 255) / 256), (uint32_t)n_users, 1,
                256, 1, 1,
                scbufs, 1, &sc, sizeof(sc),
                (const void* const*)conv_ptrs, n_users, 1
            );
            uint8_t* wbase = reinterpret_cast<uint8_t*>(g_gdn_multi_chunk_buf);
            void* w_buf = wbase;
            void* u_buf = wbase + sz_mat;
            void* q_buf = wbase + sz_mat * 2u;
            void* k_buf = wbase + sz_mat * 3u;
            void* m_buf = wbase + sz_mat * 4u;
            void* dec_buf = wbase + sz_mat * 4u + sz_m;
            NaxGdnMultiChunkParamsHost pp{n_k_heads, n_v_heads, tot_chunks, n_users, eps < 0.0f ? -eps : eps, 0};
            const void* b1[13] = {qkv_raw, conv_w, alpha, beta, ssm_a, ssm_dt, cd, w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf};
            rad_mtl_dispatch(s, qkv_f16 ? "mtl_nax_gdn_chunk32_prep_conv_multi_f16" : "mtl_nax_gdn_chunk32_prep_conv_multi", (uint32_t)tot_chunks, (uint32_t)n_v_heads, 1, 128, 1, 1, b1, 13, &pp, sizeof(pp));
            NaxGdnMultiChunkParamsHost ps{n_k_heads, sf16 ? -n_v_heads : n_v_heads, tot_chunks, n_users, eps < 0.0f ? -eps : eps, use_out_f16};
            const void* b2[8] = {w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf, ud, out};
            rad_mtl_dispatch_res(
                s, "mtl_nax_gdn_chunk32_state_r32_multi",
                4, (uint32_t)n_v_heads, (uint32_t)n_users,
                256, 1, 1,
                b2, 8, &ps, sizeof(ps),
                (const void* const*)ssm_ptrs, n_users, 1
            );
            int nk = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
            RadLlmGdnNormHost np{nk, n_v_heads, head_dim, tot_toks, eps};
            if (use_out_f16) {
                void* xi8 = nullptr;
                void* sx = nullptr;
                if (rad_mtl_alloc_pre_i8(out, 4096, tot_toks, &xi8, &sx)) {
                    const void* bi[5] = {out, z, ssm_norm, xi8, sx};
                    rad_mtl_dispatch(s, z_f16 ? "mtl_rad_llm_gdn_norm_gate_i8_ozf16" : "mtl_rad_llm_gdn_norm_gate_i8_of16", (uint32_t)tot_toks, 1, 1, 256, 1, 1, bi, 5, &np, sizeof(np));
                    return 0;
                }
            }
            const void* b3[3] = {out, z, ssm_norm};
            rad_mtl_dispatch(s, "mtl_rad_llm_gdn_norm_gate", (uint32_t)n_v_heads, (uint32_t)tot_toks, 1, 32, 1, 1, b3, 3, &np, sizeof(np));
            return 0;
        }
    }
    if (n_users >= 2 && max_off < 65535 && max_ku < 65535) {
        MtlGdnAllHost pc{};
        pc.n_users = n_users;
        pc.conv_dim = conv_dim;
        pc.d_conv = eff_d_conv;
        pc.n_k_heads = n_k_heads;
        pc.n_v_heads = n_v_heads;
        pc.has_prev = has_prev;
        pc.state_f16 = sf16;
        pc.eps = eps;
        for (int u = 0; u < n_users; ++u) {
            pc.off[u] = (uint16_t)offsets[u];
            pc.len[u] = (uint16_t)lengths[u];
        }
        rad_mtl_fill_gpu_addrs((const void* const*)conv_ptrs, pc.ptrs, n_users);
        const void* cbufs[6] = {
            (has_prev > 0) ? (const void*)prev_qkv_raw : (const void*)qkv_raw,
            (has_prev > 0) ? (const void*)d_prev_offs : (const void*)qkv_raw,
            (has_prev > 0) ? (const void*)d_prev_accs : (const void*)qkv_raw,
            qkv_raw,
            conv_w,
            qkv_conv
        };
        rad_mtl_dispatch_res(
            s, "mtl_llm_gdn_conv_silu_chain_all_roll",
            (uint32_t)((conv_dim + 255) / 256), (uint32_t)n_users, 1,
            256, 1, 1,
            cbufs, 6, &pc, sizeof(pc),
            (const void* const*)conv_ptrs, n_users, 1
        );
        rad_mtl_fill_gpu_addrs((const void* const*)ssm_ptrs, pc.ptrs, n_users);
        const void* sbufs[13] = {
            (has_prev > 0) ? (const void*)prev_qkv_conv : (const void*)qkv_conv,
            (has_prev > 0) ? (const void*)prev_alpha : (const void*)alpha,
            (has_prev > 0) ? (const void*)prev_beta : (const void*)beta,
            (has_prev > 0) ? (const void*)d_prev_offs : (const void*)alpha,
            (has_prev > 0) ? (const void*)d_prev_accs : (const void*)beta,
            qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, out
        };
        if (has_prev >= 0 && max_ku <= 4) {
            rad_mtl_dispatch_res(
                s, "mtl_llm_gdn_recur_chain_all_roll_128_k4",
                (uint32_t)n_v_heads, (uint32_t)n_users, 1,
                256, 1, 1,
                sbufs, 13, &pc, sizeof(pc),
                (const void* const*)ssm_ptrs, n_users, 1
            );
        } else if (has_prev >= 0 && max_ku <= 8) {
            rad_mtl_dispatch_res(
                s, "mtl_llm_gdn_recur_chain_all_roll_128_k8",
                (uint32_t)n_v_heads, (uint32_t)n_users, 1,
                256, 1, 1,
                sbufs, 13, &pc, sizeof(pc),
                (const void* const*)ssm_ptrs, n_users, 1
            );
        } else {
            rad_mtl_dispatch_res(
                s, "mtl_llm_gdn_recur_chain_all_roll_128",
                (uint32_t)n_v_heads, (uint32_t)n_users, 1,
                512, 1, 1,
                sbufs, 13, &pc, sizeof(pc),
                (const void* const*)ssm_ptrs, n_users, 1
            );
        }
        return 0;
    }
    void* out_dst = (void*)out;
    int sf16_arg = sf16;
    if (out_f16) {
        if (tot_toks < 2) return 1;
        out_dst = rad_mtl_alloc_xf16_for_f32(out, nullptr, n_v_heads * 128, tot_toks);
        if (!out_dst) return 1;
        sf16_arg |= 2;
    }

    static int verify_chunk32 = -1;
    if (verify_chunk32 < 0) {
        const char* ev = getenv("RAD_GDN_VERIFY_CHUNK32");
        verify_chunk32 = (ev && ev[0] == '1') ? 1 : 0;
    }
    static int fused_b16 = -1;
    if (fused_b16 < 0) {
        const char* ev = getenv("RAD_GDN_FUSED_B16");
        fused_b16 = (ev && ev[0] == '0') ? 0 : 1;
    }

    if (n_users == 1 && verify_chunk32 && max_ku >= 48 && rad_mtl_has_nax()) {
        int ou = offsets[0];
        int ku = lengths[0];
        int prev_ku = gdn_get_last_ku(ssm_ptrs[0]);
        int n_chunks = (ku + 31) >> 5;
        int prev_chunks = (has_prev > 0) ? ((prev_ku > 0) ? (((prev_ku + 31) >> 5) > 8 ? 8 : ((prev_ku + 31) >> 5)) : 8) : 0;
        int ws_chunks = (n_chunks > prev_chunks) ? n_chunks : prev_chunks;
        size_t nhc = (size_t)n_v_heads * (size_t)ws_chunks;
        size_t sz_mat = ((nhc * 4096u * 2u) + 255u) & ~255u;
        size_t sz_m = ((nhc * 1024u * 2u) + 255u) & ~255u;
        size_t sz_dec = ((nhc * 4u) + 255u) & ~255u;
        size_t sz_out = out_f16 ? ((((size_t)ku * (size_t)n_v_heads * 128u * 4u) + 255u) & ~255u) : 0u;
        size_t need_ws = sz_mat * 4u + sz_m + sz_dec + sz_out;
        if (ensure_gdn_chunk_ws(s, need_ws)) {
            uint8_t* wbase = reinterpret_cast<uint8_t*>(g_gdn_multi_chunk_buf);
            void* w_buf = wbase;
            void* u_buf = wbase + sz_mat;
            void* q_buf = wbase + sz_mat * 2u;
            void* k_buf = wbase + sz_mat * 3u;
            void* m_buf = wbase + sz_mat * 4u;
            void* dec_buf = wbase + sz_mat * 4u + sz_m;
            void* out_tmp = out_f16 ? (void*)(wbase + sz_mat * 4u + sz_m + sz_dec) : (void*)(out + (size_t)ou * (size_t)n_v_heads * 128u);

            MtlGdnMulti8Host cp{};
            cp.nb = 1;
            cp.u_base = 0;
            cp.conv_dim = conv_dim;
            cp.d_conv = eff_d_conv;
            cp.n_k_heads = n_k_heads;
            cp.n_v_heads = n_v_heads;
            cp.has_prev = has_prev;
            cp.state_f16 = sf16_arg;
            cp.eps = eps;
            const void* cbufs[14];
            cbufs[0] = (has_prev > 0) ? (const void*)prev_qkv_raw : (const void*)qkv_raw;
            cbufs[1] = (has_prev > 0) ? (const void*)d_prev_offs : (const void*)qkv_raw;
            cbufs[2] = (has_prev > 0) ? (const void*)d_prev_accs : (const void*)qkv_raw;
            cbufs[3] = qkv_raw;
            cbufs[4] = conv_w;
            cbufs[5] = qkv_conv;
            for (int i = 0; i < 8; ++i) {
                cp.off[i] = (i == 0) ? ou : 0;
                cp.len[i] = (i == 0) ? ku : 0;
                cbufs[6 + i] = conv_ptrs[0];
            }
            rad_mtl_dispatch(s, "mtl_llm_gdn_conv_silu_chain_multi8_roll", (uint32_t)((conv_dim + 255) / 256), 1, 1, 256, 1, 1, cbufs, 14, &cp, sizeof(cp));

            float aeps = eps < 0.0f ? -eps : eps;
            if (has_prev > 0) {
                NaxGdnDprevHost dp_p{n_k_heads, n_v_heads, prev_chunks, aeps};
                const void* pbufs[11] = {prev_qkv_conv, prev_alpha, prev_beta, d_prev_offs, d_prev_accs, ssm_a, ssm_dt, w_buf, u_buf, k_buf, dec_buf};
                rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_prep_dprev", (uint32_t)prev_chunks, (uint32_t)n_v_heads, 1, 128, 1, 1, pbufs, 11, &dp_p, sizeof(dp_p));
                NaxGdnDprevHost dp_s{n_k_heads, sf16 ? -n_v_heads : n_v_heads, prev_chunks, aeps};
                const void* c_sbufs[12] = {w_buf, u_buf, k_buf, dec_buf, prev_qkv_conv, prev_alpha, prev_beta, d_prev_offs, d_prev_accs, ssm_a, ssm_dt, ssm_ptrs[0]};
                rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_commit_dprev_r32", 4, (uint32_t)n_v_heads, 1, 256, 1, 1, c_sbufs, 12, &dp_s, sizeof(dp_s));
            }

            const float* qkv_u = qkv_conv + (size_t)ou * (size_t)conv_dim;
            const float* a_u = alpha + (size_t)ou * (size_t)n_v_heads;
            const float* b_u = beta + (size_t)ou * (size_t)n_v_heads;
            const float* z_u = z + (size_t)ou * (size_t)n_v_heads * 128u;
            NaxGdnChunkSingleHost pp{n_k_heads, n_v_heads, ku, n_chunks, aeps};
            const void* b1[11] = {qkv_u, a_u, b_u, ssm_a, ssm_dt, w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf};
            rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_prep", (uint32_t)n_chunks, (uint32_t)n_v_heads, 1, 128, 1, 1, b1, 11, &pp, sizeof(pp));

            NaxGdnVerifySingleHost vs{n_k_heads, sf16 ? -n_v_heads : n_v_heads, ku, n_chunks, aeps, (has_prev < 0) ? 1 : 0, (has_prev == -2) ? 1 : 0, 0};
            const void* b2[8] = {w_buf, u_buf, q_buf, k_buf, m_buf, dec_buf, ssm_ptrs[0], out_tmp};
            rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_state_r32_fast", 4, (uint32_t)n_v_heads, 1, 256, 1, 1, b2, 8, &vs, sizeof(vs));

            int nk_abs = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
            RadLlmGdnNormHost np{nk_abs, n_v_heads, 128, ku, eps};
            if (out_f16) {
                void* out_h_u = (uint8_t*)out_dst + (size_t)ou * (size_t)n_v_heads * 128u * 2u;
                const void* b3[4] = {out_tmp, z_u, ssm_norm, out_h_u};
                rad_mtl_dispatch(s, "mtl_rad_llm_gdn_norm_gate_to_f16", (uint32_t)n_v_heads, (uint32_t)ku, 1, 32, 1, 1, b3, 4, &np, sizeof(np));
            } else {
                const void* b3[3] = {out_tmp, z_u, ssm_norm};
                rad_mtl_dispatch(s, "mtl_rad_llm_gdn_norm_gate", (uint32_t)n_v_heads, (uint32_t)ku, 1, 32, 1, 1, b3, 3, &np, sizeof(np));
            }
            gdn_set_last_ku(ssm_ptrs[0], ku);
            return 0;
        }
    }

    int nk_abs_chk = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
    int grp_chk = (nk_abs_chk > 0) ? (n_v_heads / nk_abs_chk) : 0;
    if (n_users == 1 && fused_b16 && max_ku >= 1 && max_ku <= 16 && nk_abs_chk > 0 && (n_v_heads % nk_abs_chk) == 0 && (has_prev >= 0 || grp_chk == 1)) {
        int f_has_prev = has_prev;
        if (has_prev > 0) {
            int ssm_bit = 1;
            int qk_bit = (grp_chk == 1) ? 2 : 0;
            if (grp_chk > 1) {
                int qk_dim = nk_abs_chk * 256;
                MtlGdnCommitConvQkHost qkp{conv_dim, qk_dim};
                const void* qkbufs[4] = {prev_qkv_raw, d_prev_offs, d_prev_accs, conv_ptrs[0]};
                rad_mtl_dispatch(s, "mtl_llm_gdn_commit_conv_qk", (uint32_t)((qk_dim + 255) / 256), 1, 1, 256, 1, 1, qkbufs, 4, &qkp, sizeof(qkp));
            }
            int prev_ku = gdn_get_last_ku(ssm_ptrs[0]);
            if (prev_ku >= 24 && verify_chunk32 && rad_mtl_has_nax()) {
                int prev_chunks = (prev_ku + 31) >> 5;
                if (prev_chunks > 8) prev_chunks = 8;
                size_t nhc = (size_t)n_v_heads * (size_t)prev_chunks;
                size_t sz_mat = ((nhc * 4096u * 2u) + 255u) & ~255u;
                size_t sz_dec = ((nhc * 4u) + 255u) & ~255u;
                if (ensure_gdn_chunk_ws(s, sz_mat * 3u + sz_dec)) {
                    uint8_t* wbase = reinterpret_cast<uint8_t*>(g_gdn_multi_chunk_buf);
                    void* w_buf = wbase;
                    void* u_buf = wbase + sz_mat;
                    void* k_buf = wbase + sz_mat * 2u;
                    void* dec_buf = wbase + sz_mat * 3u;
                    float aeps = eps < 0.0f ? -eps : eps;
                    NaxGdnDprevHost dp_p{n_k_heads, n_v_heads, prev_chunks, aeps};
                    const void* pbufs[11] = {prev_qkv_conv, prev_alpha, prev_beta, d_prev_offs, d_prev_accs, ssm_a, ssm_dt, w_buf, u_buf, k_buf, dec_buf};
                    rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_prep_dprev", (uint32_t)prev_chunks, (uint32_t)n_v_heads, 1, 128, 1, 1, pbufs, 11, &dp_p, sizeof(dp_p));
                    NaxGdnDprevHost dp_s{n_k_heads, sf16 ? -n_v_heads : n_v_heads, prev_chunks, aeps};
                    const void* c_sbufs[12] = {w_buf, u_buf, k_buf, dec_buf, prev_qkv_conv, prev_alpha, prev_beta, d_prev_offs, d_prev_accs, ssm_a, ssm_dt, ssm_ptrs[0]};
                    rad_mtl_dispatch(s, "mtl_nax_gdn_chunk32_commit_dprev_r32", 4, (uint32_t)n_v_heads, 1, 256, 1, 1, c_sbufs, 12, &dp_s, sizeof(dp_s));
                    ssm_bit = 0;
                }
            }
            f_has_prev = ssm_bit | qk_bit | 4;
        }
        MtlGdnFusedB16Host fp{};
        fp.off = offsets[0];
        fp.len = lengths[0];
        fp.conv_dim = conv_dim;
        fp.n_k_heads = n_k_heads;
        fp.n_v_heads = n_v_heads;
        fp.has_prev = f_has_prev;
        fp.state_f16 = sf16_arg;
        fp.eps = eps;
        const void* fbufs[18] = {
            (has_prev > 0) ? (const void*)prev_qkv_raw : (const void*)qkv_raw,
            (has_prev > 0) ? (const void*)prev_qkv_conv : (const void*)qkv_conv,
            (has_prev > 0) ? (const void*)prev_alpha : (const void*)alpha,
            (has_prev > 0) ? (const void*)prev_beta : (const void*)beta,
            (has_prev > 0) ? (const void*)d_prev_offs : (const void*)alpha,
            (has_prev > 0) ? (const void*)d_prev_accs : (const void*)beta,
            qkv_raw, conv_w, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm,
            conv_ptrs[0], ssm_ptrs[0], out_dst
        };
        rad_mtl_dispatch(s, "mtl_llm_gdn_fused_conv_recur_b16_128", (uint32_t)n_v_heads, 1, 1, 512, 1, 1, fbufs, 18, &fp, sizeof(fp));
        gdn_set_last_ku(ssm_ptrs[0], lengths[0]);
        return 0;
    }
    if (n_users == 1) gdn_set_last_ku(ssm_ptrs[0], lengths[0]);
    for (int u0 = 0; u0 < n_users; u0 += 8) {
        int nb = (n_users - u0 > 8) ? 8 : (n_users - u0);
        MtlGdnMulti8Host p{};
        p.nb = nb;
        p.u_base = u0;
        p.conv_dim = conv_dim;
        p.d_conv = eff_d_conv;
        p.n_k_heads = n_k_heads;
        p.n_v_heads = n_v_heads;
        p.has_prev = has_prev;
        p.state_f16 = sf16_arg;
        p.eps = eps;
        const void* cbufs[14];
        cbufs[0] = (has_prev > 0) ? (const void*)prev_qkv_raw : (const void*)qkv_raw;
        cbufs[1] = (has_prev > 0) ? (const void*)d_prev_offs : (const void*)qkv_raw;
        cbufs[2] = (has_prev > 0) ? (const void*)d_prev_accs : (const void*)qkv_raw;
        cbufs[3] = qkv_raw;
        cbufs[4] = conv_w;
        cbufs[5] = qkv_conv;
        const void* sbufs[21];
        sbufs[0] = (has_prev > 0) ? (const void*)prev_qkv_conv : (const void*)qkv_conv;
        sbufs[1] = (has_prev > 0) ? (const void*)prev_alpha : (const void*)alpha;
        sbufs[2] = (has_prev > 0) ? (const void*)prev_beta : (const void*)beta;
        sbufs[3] = (has_prev > 0) ? (const void*)d_prev_offs : (const void*)alpha;
        sbufs[4] = (has_prev > 0) ? (const void*)d_prev_accs : (const void*)beta;
        sbufs[5] = qkv_conv;
        sbufs[6] = z;
        sbufs[7] = alpha;
        sbufs[8] = beta;
        sbufs[9] = ssm_a;
        sbufs[10] = ssm_dt;
        sbufs[11] = ssm_norm;
        sbufs[12] = out_dst;
        int max_ku = 0;
        for (int i = 0; i < 8; ++i) {
            int ui = u0 + ((i < nb) ? i : 0);
            p.off[i] = (i < nb) ? offsets[ui] : 0;
            int lu = (i < nb) ? lengths[ui] : 0;
            p.len[i] = lu;
            if (lu > max_ku) max_ku = lu;
            cbufs[6 + i] = conv_ptrs[ui];
            sbufs[13 + i] = ssm_ptrs[ui];
        }
        rad_mtl_dispatch(s, "mtl_llm_gdn_conv_silu_chain_multi8_roll", (uint32_t)((conv_dim + 255) / 256), (uint32_t)nb, 1, 256, 1, 1, cbufs, 14, &p, sizeof(p));
        if (has_prev >= 0 && max_ku <= 4) {
            rad_mtl_dispatch(s, "mtl_llm_gdn_recur_chain_multi8_roll_128_k4", (uint32_t)n_v_heads, (uint32_t)nb, 1, 256, 1, 1, sbufs, 21, &p, sizeof(p));
        } else {
            rad_mtl_dispatch(s, "mtl_llm_gdn_recur_chain_multi8_roll_128", (uint32_t)n_v_heads, (uint32_t)nb, 1, 512, 1, 1, sbufs, 21, &p, sizeof(p));
        }
    }
    return 0;
}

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

extern "C" int rad_llm_lm_head_screen_sample_seeded(
    hipStream_t s, const uint8_t* w_exact, int w_fmt, const void* xq, const float* x_f32,
    int n_vocab, int k_dim, int b, int use_subset, int n_sub,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed,
    const int* d_draft_toks, int* d_tok_out, float* d_conf_out)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_SCREEN_LM_HEAD");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    static int exact_bar_en = -1;
    if (exact_bar_en < 0) {
        const char* ev = getenv("RAD_Q2U_EXACT_BAR");
        exact_bar_en = (ev && ev[0] == '0') ? 0 : 1;
    }
    int max_b = 1024;
    bool fmt_ok = (w_fmt == 8 || w_fmt == 1 || w_fmt == 2 || w_fmt == 16 || w_fmt == 30);
    if (!enabled || !fmt_ok || n_vocab < 65536 || (k_dim & 31) != 0 || b < 0 || b > max_b) {
        return 1;
    }
    int nblk = k_dim >> 5;
    MtlQ2uEntry* e = mtl_q2u_get(s, w_exact, n_vocab, k_dim, w_fmt);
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
    int chunk_lim = e->is_tp ? 256 : 8;
    int scratch_b = (b > chunk_lim) ? chunk_lim : b;
    if (!mtl_q2u_ensure_scratch(s, (size_t)scratch_b * (size_t)n_tiles)) return 1;
    int target_m = (top_k == -16) ? 256 : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? (top_k * 8 > 512 ? 512 : top_k * 8) : 256) : 128);
    int use_err = (exact_bar_en && e->row_err != nullptr) ? 1 : 0;
    const void* rerr_buf = e->row_err ? e->row_err : (const void*)d_tok_out;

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
            if (w_fmt == 8) {
                Q2uRescoreHost rp{
                    n_tiles, nblk, target_m, sub_ids ? 1 : 0, d_conf_out ? 1 : 0,
                    softcap, temp, top_k, top_p, min_p, seed,
                    use_err, d_draft_toks ? 1 : 0, n_vocab, 8
                };
                const void* rbufs[11] = {
                    w_exact, xq_use, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
                    sub_ids ? sub_ids : (const void*)d_tok_out,
                    d_tok_out,
                    d_conf_out ? (void*)d_conf_out : (void*)d_tok_out,
                    rerr_buf,
                    d_draft_toks ? (const void*)d_draft_toks : (const void*)d_tok_out
                };
                rad_mtl_dispatch(s, "mtl_q2u_rescore_exact", 1, 1, 1, 256, 1, 1, rbufs, 11, &rp, sizeof(rp));
            } else {
                void* xh1 = x_f32 ? mtl_q2u_get_xh_fallback(s, x_f32, k_dim, 1) : rad_mtl_ensure_xf16_for_xq(s, xq_use, k_dim, 1);
                if (!xh1) return 1;
                Q2uRescoreHost rp{
                    n_tiles, nblk, target_m, sub_ids ? 1 : 0, d_conf_out ? 1 : 0,
                    softcap, temp, top_k, top_p, min_p, seed,
                    use_err, d_draft_toks ? 1 : 0, n_vocab, w_fmt
                };
                const void* rbufs[11] = {
                    w_exact, xh1, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
                    sub_ids ? sub_ids : (const void*)d_tok_out,
                    d_tok_out,
                    d_conf_out ? (void*)d_conf_out : (void*)d_tok_out,
                    rerr_buf,
                    d_draft_toks ? (const void*)d_draft_toks : (const void*)d_tok_out
                };
                rad_mtl_dispatch(s, "mtl_nax_q2u_rescore_exact_f16", 1, 1, 1, 256, 1, 1, rbufs, 11, &rp, sizeof(rp));
            }
            return 0;
        }
        void* xh = x_f32 ? mtl_q2u_get_xh_fallback(s, x_f32, k_dim, b) : (xq ? rad_mtl_ensure_xf16_for_xq(s, xq, k_dim, b) : nullptr);
        if (!xh) return 1;
        int out_stride = (top_k == -16) ? 16 : 1;
        for (int off = 0; off < b; off += 256) {
            int cb = (b - off > 256) ? 256 : (b - off);
            const void* xh_chunk = (const uint8_t*)xh + (size_t)off * (size_t)k_dim * 2u;
            int* tok_chunk = d_tok_out + off * out_stride;
            float* conf_chunk = d_conf_out ? (d_conf_out + off * out_stride) : nullptr;
            const int* draft_chunk = d_draft_toks ? (d_draft_toks + off) : nullptr;
            Q2uTpScreenHost sp{n_eff, k_dim, n_tiles, cb};
            const void* sbufs[6] = {w_use, xh_chunk, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum};
            if (cb >= 2 && cb <= 4) {
                rad_mtl_dispatch(s, "mtl_nax_q2u_tp_screen_b4", (uint32_t)n_tiles, 1, 1, 128, 1, 1, sbufs, 6, &sp, sizeof(sp));
            } else if (cb <= 16) {
                rad_mtl_dispatch(s, "mtl_nax_q2u_tp_screen_b16", (uint32_t)((n_tiles + 1) / 2), 1, 1, 128, 1, 1, sbufs, 6, &sp, sizeof(sp));
            } else {
                rad_mtl_dispatch(s, "mtl_nax_q2u_tp_screen_b64", (uint32_t)((n_tiles + 3) / 4), (uint32_t)((cb + 31) / 32), 1, 128, 1, 1, sbufs, 6, &sp, sizeof(sp));
            }
            Q2uRescoreHost rp{
                n_tiles, nblk, target_m, sub_ids ? 1 : 0, conf_chunk ? 1 : 0,
                softcap, temp, top_k, top_p, min_p,
                seed ^ ((uint64_t)off * 0x9e3779b97f4a7c15ULL),
                use_err, draft_chunk ? 1 : 0, n_vocab, w_fmt
            };
            const void* rbufs[11] = {
                w_exact, xh_chunk, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
                sub_ids ? sub_ids : (const void*)tok_chunk,
                tok_chunk,
                conf_chunk ? (void*)conf_chunk : (void*)tok_chunk,
                rerr_buf,
                draft_chunk ? (const void*)draft_chunk : (const void*)tok_chunk
            };
            rad_mtl_dispatch(s, "mtl_nax_q2u_rescore_exact_f16", (uint32_t)cb, 1, 1, 256, 1, 1, rbufs, 11, &rp, sizeof(rp));
        }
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
            softcap, temp, top_k, top_p, min_p, seed,
            use_err, d_draft_toks ? 1 : 0, n_vocab, 0
        };
        const void* rbufs[11] = {
            w_exact, xq_use, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
            sub_ids ? sub_ids : (const void*)d_tok_out,
            d_tok_out,
            d_conf_out ? (void*)d_conf_out : (void*)d_tok_out,
            rerr_buf,
            d_draft_toks ? (const void*)d_draft_toks : (const void*)d_tok_out
        };
        rad_mtl_dispatch(s, "mtl_q2u_rescore_exact", 1, 1, 1, 256, 1, 1, rbufs, 11, &rp, sizeof(rp));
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
        const int* draft_chunk = d_draft_toks ? (d_draft_toks + off) : nullptr;
        Q2uScreenHost sp{n_eff, nblk, n_tiles, cb};
        const void* sbufs[6] = {w_use, xq_chunk, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum};
        rad_mtl_dispatch(s, kScreenNames[cb], (uint32_t)n_tiles, 1, 1, 256, 1, 1, sbufs, 6, &sp, sizeof(sp));
        Q2uRescoreHost rp{
            n_tiles, nblk, target_m, sub_ids ? 1 : 0, conf_chunk ? 1 : 0,
            softcap, temp, top_k, top_p, min_p,
            seed ^ ((uint64_t)off * 0x9e3779b97f4a7c15ULL),
            use_err, draft_chunk ? 1 : 0, n_vocab, 0
        };
        const void* rbufs[11] = {
            w_exact, xq_chunk, g_mtl_cand_scores, g_mtl_cand_ids, g_mtl_tile_max, g_mtl_tile_sum,
            sub_ids ? sub_ids : (const void*)tok_chunk,
            tok_chunk,
            conf_chunk ? (void*)conf_chunk : (void*)tok_chunk,
            rerr_buf,
            draft_chunk ? (const void*)draft_chunk : (const void*)tok_chunk
        };
        rad_mtl_dispatch(s, "mtl_q2u_rescore_exact", (uint32_t)cb, 1, 1, 256, 1, 1, rbufs, 11, &rp, sizeof(rp));
    }
    return 0;
}

extern "C" int rad_llm_lm_head_screen_sample(
    hipStream_t s, const uint8_t* w_exact, int w_fmt, const void* xq, const float* x_f32,
    int n_vocab, int k_dim, int b, int use_subset, int n_sub,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed,
    int* d_tok_out, float* d_conf_out)
{
    return rad_llm_lm_head_screen_sample_seeded(
        s, w_exact, w_fmt, xq, x_f32, n_vocab, k_dim, b, use_subset, n_sub,
        softcap, temp, top_k, top_p, min_p, seed, nullptr, d_tok_out, d_conf_out
    );
}

struct MtlEpMaskHost {
    int total_pairs;
    int exp_start;
    int exp_count;
};

struct MtlPleCommitOneHost {
    int off;
    int n_acc;
    int hc_dim;
    int hist;
};

struct MtlPleTreeOneHost {
    int off;
    int len;
    int hc_dim;
    int kern;
    int dil;
};

struct MtlQsaPrepKOneHost {
    int off;
    int len;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int has_norm_w;
};

extern "C" int rad_llm_bf16_suppress(int) { return 0; }
extern "C" void rad_llm_nvfp4_allow_w(const void*) {}
extern "C" void rad_llm_nvfp3_allow_w(const void*) {}
extern "C" void rad_llm_precompute_shared_gate(void*, const float*, const float*, int, int) {}
extern "C" int rad_llm_hc_ring_prefill(void*, int, const float*, const float*, const float*, const float*, float*, float*, const float*, const uint8_t*, int, int, int, const uint8_t*, int, float*, void*, int, int, int, float, int) { return 1; }
extern "C" void rad_llm_qsa_kmx_invalidate(const void*) {}

struct MtlPleCommitMulti8Host {
    int off[8];
    int n_acc[8];
    int nb;
    int hc_dim;
    int hist;
};

struct MtlPleTreeMulti8Host {
    int off[8];
    int len[8];
    int nb;
    int hc_dim;
    int kern;
    int dil;
};

struct MtlQsaPrepKMulti8Host {
    int off[8];
    int len[8];
    int nb;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int has_norm_w;
};

struct MtlPleCommitAll256Host {
    uint64_t cp[256];
    uint16_t off[256];
    uint16_t n_acc[256];
    int nb;
    int hc_dim;
    int hist;
    int pad;
};

struct MtlPleTreeAll256Host {
    uint64_t cp[256];
    uint16_t off[256];
    uint16_t len[256];
    int nb;
    int hc_dim;
    int kern;
    int dil;
};

struct MtlQsaPrepKAll128Host {
    uint64_t kr[128];
    uint64_t kp[128];
    uint16_t off[128];
    uint16_t len[128];
    int nb;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int has_norm_w;
};

extern "C" int rad_llm_ple_conv_commit_multi(
    void* s_v, const float* gv_normed, const int* d_path,
    float* const* conv_ptrs, const int* offs, const int* accs,
    int hc_dim, int hist, int n_users)
{
    if (n_users <= 0 || n_users > 256 || hist <= 0 || hist > 16 || hc_dim <= 0) return 1;
    hipStream_t s = (hipStream_t)s_v;
    uint32_t gx = (uint32_t)((hc_dim + 255) / 256);
    if (n_users >= 2) {
        MtlPleCommitAll256Host p{};
        p.nb = n_users;
        p.hc_dim = hc_dim;
        p.hist = hist;
        const void* ctmp[256];
        const void* res[256];
        int nr = 0;
        for (int i = 0; i < n_users; ++i) {
            p.off[i] = (uint16_t)offs[i];
            p.n_acc[i] = conv_ptrs[i] ? (uint16_t)accs[i] : 0u;
            ctmp[i] = conv_ptrs[i] ? (const void*)conv_ptrs[i] : (const void*)gv_normed;
            if (conv_ptrs[i]) res[nr++] = conv_ptrs[i];
        }
        rad_mtl_fill_gpu_addrs(ctmp, p.cp, n_users);
        const void* bufs[2] = {gv_normed, d_path};
        rad_mtl_dispatch_res(s, "mtl_ple_conv_commit_all256", gx, (uint32_t)n_users, 1, 256, 1, 1, bufs, 2, &p, sizeof(p), res, nr, 1);
        return 0;
    }
    for (int u0 = 0; u0 < n_users; u0 += 8) {
        int nb = (n_users - u0 > 8) ? 8 : (n_users - u0);
        MtlPleCommitMulti8Host p{};
        p.nb = nb;
        p.hc_dim = hc_dim;
        p.hist = hist;
        const void* bufs[10];
        bufs[0] = gv_normed;
        bufs[1] = d_path;
        for (int i = 0; i < 8; ++i) {
            int ui = u0 + ((i < nb) ? i : 0);
            p.off[i] = (i < nb) ? offs[ui] : 0;
            p.n_acc[i] = (i < nb && conv_ptrs[ui]) ? accs[ui] : 0;
            bufs[2 + i] = conv_ptrs[ui] ? (const void*)conv_ptrs[ui] : (const void*)gv_normed;
        }
        rad_mtl_dispatch(s, "mtl_ple_conv_commit_multi8", gx, (uint32_t)nb, 1, 256, 1, 1, bufs, 10, &p, sizeof(p));
    }
    return 0;
}

extern "C" int rad_llm_ple_conv_add_tree_multi(
    void* s_v, const float* gv, const float* gv_normed, const float* conv_w,
    const float* const* conv_ptrs, const int* offs, const int* lens, const int* d_parent,
    float* streams, int hc_dim, int kern, int dil, int n_users, int max_ku)
{
    if (n_users < 1 || n_users > 256 || max_ku <= 0 || kern <= 0 || kern > 8 || hc_dim <= 0) return 1;
    hipStream_t s = (hipStream_t)s_v;
    uint32_t gx = (uint32_t)((hc_dim + 255) / 256);
    if (n_users >= 2) {
        MtlPleTreeAll256Host p{};
        p.nb = n_users;
        p.hc_dim = hc_dim;
        p.kern = kern;
        p.dil = dil;
        const void* ctmp[256];
        const void* res[256];
        int nr = 0;
        int loc_max = 0;
        for (int i = 0; i < n_users; ++i) {
            p.off[i] = (uint16_t)offs[i];
            int lu = conv_ptrs[i] ? lens[i] : 0;
            p.len[i] = (uint16_t)lu;
            if (lu > loc_max) loc_max = lu;
            ctmp[i] = conv_ptrs[i] ? (const void*)conv_ptrs[i] : (const void*)gv;
            if (conv_ptrs[i]) res[nr++] = conv_ptrs[i];
        }
        if (loc_max > 0) {
            rad_mtl_fill_gpu_addrs(ctmp, p.cp, n_users);
            const void* bufs[5] = {gv, gv_normed, conv_w, d_parent, streams};
            rad_mtl_dispatch_res(s, "mtl_ple_conv_add_tree_all256", gx, (uint32_t)loc_max, (uint32_t)n_users, 256, 1, 1, bufs, 5, &p, sizeof(p), res, nr, 0);
        }
        return 0;
    }
    for (int u0 = 0; u0 < n_users; u0 += 8) {
        int nb = (n_users - u0 > 8) ? 8 : (n_users - u0);
        MtlPleTreeMulti8Host p{};
        p.nb = nb;
        p.hc_dim = hc_dim;
        p.kern = kern;
        p.dil = dil;
        const void* bufs[13];
        bufs[0] = gv;
        bufs[1] = gv_normed;
        bufs[2] = conv_w;
        bufs[3] = d_parent;
        bufs[4] = streams;
        int loc_max = 0;
        for (int i = 0; i < 8; ++i) {
            int ui = u0 + ((i < nb) ? i : 0);
            p.off[i] = (i < nb) ? offs[ui] : 0;
            int lu = (i < nb && conv_ptrs[ui]) ? lens[ui] : 0;
            p.len[i] = lu;
            if (lu > loc_max) loc_max = lu;
            bufs[5 + i] = conv_ptrs[ui] ? (const void*)conv_ptrs[ui] : (const void*)gv;
        }
        if (loc_max > 0) {
            rad_mtl_dispatch(s, "mtl_ple_conv_add_tree_multi8", gx, (uint32_t)loc_max, (uint32_t)nb, 256, 1, 1, bufs, 13, &p, sizeof(p));
        }
    }
    return 0;
}

extern "C" int rad_llm_qsa_prep_k_multi(
    void* s_v, const float* k_raw_in, const float* k_norm_w,
    uint16_t* const* kr_ptrs, uint16_t* const* kp_ptrs, const int* offs, const int* lens,
    const int* d_pos, const int* d_kv_pos, int n_users, int idx_dim, int kpool,
    int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    if (n_users < 1 || n_users > 256 || idx_dim != 128 || kpool < 2 || kpool > 16) return 1;
    hipStream_t s = (hipStream_t)s_v;
    if (n_users >= 2) {
        const void* bufs[4] = {k_raw_in, k_norm_w ? k_norm_w : k_raw_in, d_pos, d_kv_pos};
        const void* res[256];
        for (int u0 = 0; u0 < n_users; u0 += 128) {
            int nb = (n_users - u0 > 128) ? 128 : (n_users - u0);
            MtlQsaPrepKAll128Host p{};
            p.nb = nb;
            p.idx_dim = idx_dim;
            p.kpool = kpool;
            p.rope_dim = rope_dim;
            p.max_ctx = max_ctx;
            p.rope_theta = rope_theta;
            p.eps = eps;
            p.neox = neox;
            p.norm_offset = norm_offset;
            p.has_norm_w = k_norm_w ? 1 : 0;
            const void* rtmp[128];
            const void* ptmp[128];
            int nr = 0;
            for (int i = 0; i < nb; ++i) {
                int ui = u0 + i;
                p.off[i] = (uint16_t)offs[ui];
                int lu = (kr_ptrs[ui] && kp_ptrs[ui]) ? lens[ui] : 0;
                p.len[i] = (uint16_t)lu;
                rtmp[i] = kr_ptrs[ui] ? (const void*)kr_ptrs[ui] : (const void*)k_raw_in;
                ptmp[i] = kp_ptrs[ui] ? (const void*)kp_ptrs[ui] : (const void*)k_raw_in;
                if (kr_ptrs[ui]) res[nr++] = kr_ptrs[ui];
                if (kp_ptrs[ui]) res[nr++] = kp_ptrs[ui];
            }
            rad_mtl_fill_gpu_addrs(rtmp, p.kr, nb);
            rad_mtl_fill_gpu_addrs(ptmp, p.kp, nb);
            rad_mtl_dispatch_res(s, "mtl_qsa_prep_k_all128", (uint32_t)nb, 1, 1, 32, 1, 1, bufs, 4, &p, sizeof(p), res, nr, 1);
        }
        return 0;
    }
    for (int u0 = 0; u0 < n_users; u0 += 8) {
        int nb = (n_users - u0 > 8) ? 8 : (n_users - u0);
        MtlQsaPrepKMulti8Host p{};
        p.nb = nb;
        p.idx_dim = idx_dim;
        p.kpool = kpool;
        p.rope_dim = rope_dim;
        p.max_ctx = max_ctx;
        p.rope_theta = rope_theta;
        p.eps = eps;
        p.neox = neox;
        p.norm_offset = norm_offset;
        p.has_norm_w = k_norm_w ? 1 : 0;
        const void* bufs[20];
        bufs[0] = k_raw_in;
        bufs[1] = k_norm_w ? k_norm_w : k_raw_in;
        bufs[2] = d_pos;
        bufs[3] = d_kv_pos;
        for (int i = 0; i < 8; ++i) {
            int ui = u0 + ((i < nb) ? i : 0);
            p.off[i] = (i < nb) ? offs[ui] : 0;
            p.len[i] = (i < nb && kr_ptrs[ui] && kp_ptrs[ui]) ? lens[ui] : 0;
            bufs[4 + i] = kr_ptrs[ui] ? (const void*)kr_ptrs[ui] : (const void*)k_raw_in;
            bufs[12 + i] = kp_ptrs[ui] ? (const void*)kp_ptrs[ui] : (const void*)k_raw_in;
        }
        rad_mtl_dispatch(s, "mtl_qsa_prep_k_multi8", (uint32_t)nb, 1, 1, 32, 1, 1, bufs, 20, &p, sizeof(p));
    }
    return 0;
}

extern "C" int rad_llm_multi_dev_ptrs_supported() { return 0; }
extern "C" int rad_llm_gemm_q4_f32_try(void*, const uint8_t*, const float*, float*, int, int, int) { return 1; }
extern "C" int rad_llm_gemm_q8_f32_try(void*, const uint8_t*, const float*, float*, int, int, int) { return 1; }
extern "C" int rad_llm_tq_store_kv_multi_dev(void*, const float*, const float*, uint32_t* const*, uint32_t* const*, const int*, const int*, const int*, int, int, int, int, int) { return 1; }
extern "C" int rad_llm_gqa_batch_tq_dpos_multi(void*, const float*, const uint32_t* const*, const uint32_t* const*, const int*, const int*, const int*, const uint64_t*, float*, const int*, int, int, int, int, int, int, float, int, int) { return 1; }
extern "C" int rad_llm_qsa_prep_k_multi_caps(void*, const float*, const float*, uint16_t* const*, uint16_t* const*, const int*, const int*, const uint64_t*, const int*, const int*, int, int, int, int, float, float, int, float) { return 1; }
extern "C" int rad_llm_moe_gu_act_grouped_sh_q4_0(void*, const uint8_t*, const uint8_t*, const void*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, const uint8_t*, const uint8_t*, void*, int) { return 1; }
extern "C" int rad_llm_moe_dn_grouped_sh_q4_0(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, const uint8_t*, const void*, float*, int) { return 1; }
extern "C" int rad_llm_lm_head_screen_sample_multi(void*, const uint8_t*, int, const void*, int, int, float, const int*, const float*, const int*, const float*, const float*, const uint64_t*, int, int*) { return 1; }

extern "C" int rad_llm_moe_ep_mask(void* s_v, int* d_itop, float* d_wtop, int total_pairs, int exp_start, int exp_count) {
    if (total_pairs <= 0) return 0;
    MtlEpMaskHost p{total_pairs, exp_start, exp_count};
    const void* bufs[2] = {d_itop, d_wtop};
    rad_mtl_dispatch((hipStream_t)s_v, "mtl_moe_ep_mask", (uint32_t)((total_pairs + 255) / 256), 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}
