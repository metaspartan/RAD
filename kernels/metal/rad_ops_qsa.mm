#import <Foundation/Foundation.h>
#include <stdint.h>
#include "rad_metal_rt.h"

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);

static constexpr int MQSA_SCORE_BATCH = 512;
static constexpr int MQSA_MAX_PAR_B = 16;

static int mqsa_score_batch_for(int max_pools) {
    if (max_pools <= 65552) return MQSA_SCORE_BATCH;
    int sb = (int)(33554432u / (size_t)max_pools);
    sb = (sb / 64) * 64;
    if (sb < 64) sb = 64;
    if (sb > MQSA_SCORE_BATCH) sb = MQSA_SCORE_BATCH;
    return sb;
}

static void* g_mqsa_scores = nullptr;
static size_t g_mqsa_scores_cap = 0;
static void* g_mqsa_hist = nullptr;
static void* g_mqsa_meta = nullptr;
static void* g_mqsa_cand = nullptr;
static size_t g_mqsa_cand_cap = 0;
static void* g_mqsa_union = nullptr;
static void* g_mqsa_union_cnt = nullptr;
static size_t g_mqsa_union_grps = 0;
static void* g_mqsa_sk_m = nullptr;
static void* g_mqsa_sk_l = nullptr;
static void* g_mqsa_sk_o = nullptr;
static size_t g_mqsa_sk_cap_ml = 0;
static size_t g_mqsa_sk_cap_o = 0;
static void* g_mqsa_dummy = nullptr;
static void* g_mqsa_qh = nullptr;
static size_t g_mqsa_qh_cap = 0;

static bool mqsa_ensure_qh(size_t need_bytes) {
    if (g_mqsa_qh && g_mqsa_qh_cap >= need_bytes) return true;
    if (g_mqsa_qh) (void)hipFree(g_mqsa_qh);
    size_t alloc = need_bytes < (1024ULL * 1024ULL) ? (1024ULL * 1024ULL) : need_bytes;
    if (hipMalloc(&g_mqsa_qh, alloc) != 0) { g_mqsa_qh = nullptr; g_mqsa_qh_cap = 0; return false; }
    g_mqsa_qh_cap = alloc;
    return true;
}

struct MqsaPackQParams {
    int b_cnt;
    int b_pad;
    int n_head;
    int n_head_kv;
};

static bool mqsa_ensure_dummy() {
    if (g_mqsa_dummy) return true;
    return hipMalloc(&g_mqsa_dummy, 64) == 0;
}

static bool mqsa_ensure_scores(hipStream_t s, size_t need_elems, size_t max_pools) {
    if (!mqsa_ensure_dummy()) return false;
    bool ok_s = (g_mqsa_scores && g_mqsa_scores_cap >= need_elems);
    size_t need_c = (size_t)MQSA_MAX_PAR_B * (max_pools < 32784u ? 32784u : max_pools);
    bool ok_c = (g_mqsa_hist && g_mqsa_meta && g_mqsa_cand && g_mqsa_cand_cap >= need_c);
    if (ok_s && ok_c) return true;
    if (!ok_s) {
        if (g_mqsa_scores) (void)hipFree(g_mqsa_scores);
        size_t alloc_n = need_elems < (512u * 32784u) ? (512u * 32784u) : need_elems;
        if (hipMalloc(&g_mqsa_scores, alloc_n * sizeof(uint16_t)) != 0) {
            g_mqsa_scores = nullptr; g_mqsa_scores_cap = 0; return false;
        }
        g_mqsa_scores_cap = alloc_n;
    }
    if (!g_mqsa_hist) {
        size_t hb = (size_t)MQSA_MAX_PAR_B * 256u * sizeof(uint32_t);
        if (hipMalloc(&g_mqsa_hist, hb) != 0) return false;
        rad_mtl_blit_zero(s, g_mqsa_hist, hb);
    }
    if (!g_mqsa_meta) {
        if (hipMalloc(&g_mqsa_meta, (size_t)MQSA_MAX_PAR_B * 8u * sizeof(uint32_t)) != 0) return false;
    }
    if (!g_mqsa_cand || g_mqsa_cand_cap < need_c) {
        if (g_mqsa_cand) (void)hipFree(g_mqsa_cand);
        if (hipMalloc(&g_mqsa_cand, need_c * sizeof(uint32_t)) != 0) {
            g_mqsa_cand = nullptr; g_mqsa_cand_cap = 0; return false;
        }
        g_mqsa_cand_cap = need_c;
    }
    return true;
}

static bool mqsa_ensure_union(size_t n_grps) {
    if (g_mqsa_union && g_mqsa_union_cnt && g_mqsa_union_grps >= n_grps) return true;
    if (g_mqsa_union) (void)hipFree(g_mqsa_union);
    if (g_mqsa_union_cnt) (void)hipFree(g_mqsa_union_cnt);
    size_t ag = n_grps < 256u ? 256u : n_grps;
    if (hipMalloc(&g_mqsa_union, ag * 4096u * sizeof(uint32_t)) != 0) {
        g_mqsa_union = nullptr; g_mqsa_union_cnt = nullptr; g_mqsa_union_grps = 0; return false;
    }
    if (hipMalloc(&g_mqsa_union_cnt, ag * 4u * sizeof(int)) != 0) {
        (void)hipFree(g_mqsa_union);
        g_mqsa_union = nullptr; g_mqsa_union_cnt = nullptr; g_mqsa_union_grps = 0; return false;
    }
    g_mqsa_union_grps = ag;
    return true;
}

static bool mqsa_ensure_splitk(size_t need_ml, size_t need_o) {
    if (g_mqsa_sk_m && g_mqsa_sk_l && g_mqsa_sk_o && g_mqsa_sk_cap_ml >= need_ml && g_mqsa_sk_cap_o >= need_o) return true;
    if (need_ml > g_mqsa_sk_cap_ml) {
        if (g_mqsa_sk_m) (void)hipFree(g_mqsa_sk_m);
        if (g_mqsa_sk_l) (void)hipFree(g_mqsa_sk_l);
        size_t alloc_ml = need_ml < 16384u ? 16384u : need_ml;
        if (hipMalloc(&g_mqsa_sk_m, alloc_ml * sizeof(float)) != 0) { g_mqsa_sk_m = nullptr; g_mqsa_sk_cap_ml = 0; return false; }
        if (hipMalloc(&g_mqsa_sk_l, alloc_ml * sizeof(float)) != 0) { g_mqsa_sk_l = nullptr; g_mqsa_sk_cap_ml = 0; return false; }
        g_mqsa_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_mqsa_sk_cap_o) {
        if (g_mqsa_sk_o) (void)hipFree(g_mqsa_sk_o);
        size_t alloc_o = need_o < (16384u * 256u) ? (16384u * 256u) : need_o;
        if (hipMalloc(&g_mqsa_sk_o, alloc_o * sizeof(float)) != 0) { g_mqsa_sk_o = nullptr; g_mqsa_sk_cap_o = 0; return false; }
        g_mqsa_sk_cap_o = alloc_o;
    }
    return true;
}

struct MqsaPrepParams {
    int b_cnt;
    int n_idx_h;
    int idx_dim;
    int kpool;
    int rope_dim;
    int max_ctx;
    int pool_cap;
    float rope_theta;
    float eps;
    int neox;
    float norm_offset;
    int inline_pool;
    int has_q_norm;
    int has_k_norm;
};

struct MqsaScoreParams {
    int pos0_imm;
    int has_dpos;
    int b_total;
    int t_off;
    int sb_cur;
    int kpool;
    int top_k_blocks;
    int is_tree;
    int score_stride;
    int n_splits;
    int pool_cap;
    int fuse_hist;
};

struct MqsaTopParams {
    int pos0_imm;
    int has_dpos;
    int b_cnt;
    int t_off;
    int kpool;
    int top_k_blocks;
    int is_tree;
    int score_stride;
    int n_splits;
};

struct MqsaAttnParams {
    int pos0_imm;
    int has_dpos;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int max_ctx;
    int kpool;
    int top_k_blocks;
    float softcap;
    int is_tree;
    int has_anc;
    int n_splits;
    int bits;
};

extern "C" {

int rad_llm_qsa_prep(
    hipStream_t s, const float* q_idx, const float* k_raw_in,
    const float* q_norm_w, const float* k_norm_w,
    uint16_t* k_raw_cache, uint16_t* k_pool_cache, uint16_t* q_idx_f16,
    const int* d_pos, const int* d_kv_pos,
    int b, int n_idx_h, int idx_dim, int kpool, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset
) {
    if (b <= 0 || idx_dim != 128 || n_idx_h != 4 || kpool < 2 || kpool > 16) return 1;
    int pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    int max_pools = (pool_cap + 7) & ~7;
    int sb_lim = mqsa_score_batch_for(max_pools);
    if (!mqsa_ensure_scores(s, (size_t)sb_lim * (size_t)max_pools, (size_t)max_pools)) return 1;
    (void)mqsa_ensure_union(256u);
    (void)mqsa_ensure_splitk(16384u, 16384u * 256u);

    int inline_pool = (b == 1) ? 1 : 0;
    MqsaPrepParams p{
        b, n_idx_h, idx_dim, kpool, rope_dim, max_ctx, pool_cap,
        rope_theta, eps, neox, norm_offset, inline_pool,
        q_norm_w != nullptr ? 1 : 0, k_norm_w != nullptr ? 1 : 0
    };
    const void* b1[9] = {
        q_idx, k_raw_in,
        q_norm_w ? (const void*)q_norm_w : g_mqsa_dummy,
        k_norm_w ? (const void*)k_norm_w : g_mqsa_dummy,
        k_raw_cache, k_pool_cache, q_idx_f16, d_pos, d_kv_pos
    };
    rad_mtl_dispatch(s, "mtl_qsa_store_and_q", (uint32_t)(n_idx_h + 1), (uint32_t)b, 1, 32, 1, 1, b1, 9, &p, sizeof(p));
    if (!inline_pool) {
        const void* b2[5] = {
            k_raw_cache,
            k_norm_w ? (const void*)k_norm_w : g_mqsa_dummy,
            k_pool_cache, d_pos, d_kv_pos
        };
        rad_mtl_dispatch(s, "mtl_qsa_pool_blocks", (uint32_t)b, 1, 1, 32, 1, 1, b2, 5, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_qsa_select_top(
    hipStream_t s, const uint16_t* q_idx_f16, const uint16_t* k_pool_cache,
    const int* d_pos0, int pos0_imm, int b, int n_idx_h, int idx_dim,
    int kpool, int top_k_blocks, int max_ctx, int is_tree,
    int* out_top_blocks, int* out_n_sel
) {
    if (b <= 0 || idx_dim != 128 || n_idx_h != 4 || kpool < 2 || top_k_blocks <= 0) return 1;
    int pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    int max_pools = (pool_cap + 7) & ~7;
    int sb_lim = mqsa_score_batch_for(max_pools);
    int sb_cap = (b < sb_lim) ? b : sb_lim;
    if (!mqsa_ensure_scores(s, (size_t)sb_cap * (size_t)max_pools, (size_t)max_pools)) return 1;
    const void* dp_buf = d_pos0 ? (const void*)d_pos0 : g_mqsa_dummy;
    int has_dpos = d_pos0 ? 1 : 0;

    if (b <= MQSA_MAX_PAR_B) {
        if (b == 1) {
            int b1_sp = (max_pools > 32768) ? 160 : 64;
            MqsaScoreParams sp{pos0_imm, has_dpos, 1, 0, 1, kpool, top_k_blocks, is_tree, max_pools, b1_sp, pool_cap, 1};
            const void* bufs[6] = {q_idx_f16, k_pool_cache, g_mqsa_scores, g_mqsa_hist, out_n_sel, dp_buf};
            rad_mtl_dispatch(s, "mtl_qsa_score_b1_hist", (uint32_t)b1_sp, 1, 1, 128, 1, 1, bufs, 6, &sp, sizeof(sp));
        } else {
            int bm_sp = (max_pools > 32768) ? 128 : 40;
            MqsaScoreParams sp{pos0_imm, has_dpos, b, 0, b, kpool, top_k_blocks, is_tree, max_pools, bm_sp, pool_cap, 1};
            const void* bufs[5] = {q_idx_f16, k_pool_cache, g_mqsa_scores, g_mqsa_hist, dp_buf};
            rad_mtl_dispatch(s, "mtl_qsa_score_i8_mma_hist", 1, (uint32_t)bm_sp, 1, 128, 1, 1, bufs, 5, &sp, sizeof(sp));
        }
        MqsaTopParams tp{pos0_imm, has_dpos, b, 0, kpool, top_k_blocks, is_tree, max_pools, 1};
        const void* hbufs[4] = {g_mqsa_hist, g_mqsa_meta, out_n_sel, dp_buf};
        rad_mtl_dispatch(s, "mtl_qsa_hist_thr", (uint32_t)b, 1, 1, 32, 1, 1, hbufs, 4, &tp, sizeof(tp));

        int f_sp = (b == 1) ? ((max_pools > 32768) ? 64 : 32) : ((b <= 4) ? 16 : 8);
        tp.n_splits = f_sp;
        const void* fbufs[5] = {g_mqsa_scores, g_mqsa_meta, g_mqsa_cand, out_top_blocks, dp_buf};
        rad_mtl_dispatch(s, "mtl_qsa_filter_par", (uint32_t)b, (uint32_t)f_sp, 1, 256, 1, 1, fbufs, 5, &tp, sizeof(tp));

        const void* cbufs[4] = {g_mqsa_cand, g_mqsa_meta, out_top_blocks, out_n_sel};
        rad_mtl_dispatch(s, "mtl_qsa_cand_finish", (uint32_t)b, 1, 1, 256, 1, 1, cbufs, 4, &tp, sizeof(tp));
        return 0;
    }

    int sp_n = (max_pools > 131072) ? 64 : ((max_pools > 32768) ? 32 : ((max_pools > 8192) ? 16 : 4));
    for (int t_off = 0; t_off < b; t_off += sb_lim) {
        int sb_cur = (b - t_off < sb_lim) ? (b - t_off) : sb_lim;
        MqsaScoreParams sp{pos0_imm, has_dpos, b, t_off, sb_cur, kpool, top_k_blocks, is_tree, max_pools, sp_n, pool_cap, 0};
        const void* sbufs[5] = {q_idx_f16, k_pool_cache, g_mqsa_scores, g_mqsa_hist, dp_buf};
        rad_mtl_dispatch(s, "mtl_qsa_score_i8_mma", (uint32_t)((sb_cur + 31) / 32), (uint32_t)sp_n, 1, 128, 1, 1, sbufs, 5, &sp, sizeof(sp));

        MqsaTopParams tp{pos0_imm, has_dpos, sb_cur, t_off, kpool, top_k_blocks, is_tree, max_pools, 1};
        const void* rbufs[4] = {g_mqsa_scores, out_top_blocks, out_n_sel, dp_buf};
        rad_mtl_dispatch(s, "mtl_qsa_radix_top", (uint32_t)sb_cur, 1, 1, 256, 1, 1, rbufs, 4, &tp, sizeof(tp));
    }
    return 0;
}

int rad_llm_gqa_qsa_f16(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree
) {
    if (dh != 256 || n_head_kv <= 0 || (n_head % n_head_kv) != 0) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 8 || kpool < 1 || (16 % kpool) != 0) return 1;
    if (!mqsa_ensure_dummy()) return 1;
    const void* dp_buf = d_pos0 ? (const void*)d_pos0 : g_mqsa_dummy;
    const void* anc_buf = d_tree_anc ? (const void*)d_tree_anc : g_mqsa_dummy;
    int has_dpos = d_pos0 ? 1 : 0;
    int has_anc = d_tree_anc ? 1 : 0;

    if (b == 1) {
        int n_splits = 32;
        size_t need_ml = (size_t)n_head * (size_t)n_splits;
        if (!mqsa_ensure_splitk(need_ml, need_ml * 256u)) return 1;
        MqsaAttnParams ap{pos0_imm, has_dpos, 1, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, 0, 0, n_splits, 0};
        const void* bufs[9] = {q, kc, vc, top_blocks, n_sel, g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, dp_buf};
        rad_mtl_dispatch(s, "mtl_qsa_gqa_f16_b1_dh256", (uint32_t)n_head_kv, (uint32_t)n_splits, 1, 256, 1, 1, bufs, 9, &ap, sizeof(ap));
        const void* rbufs[4] = {g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, out};
        rad_mtl_dispatch(s, "mtl_qsa_reduce_f16", (uint32_t)n_head, 1, 1, 256, 1, 1, rbufs, 4, &ap, sizeof(ap));
        return 0;
    }

    if (!has_dpos && b > 16 && ((is_tree ? pos0_imm : (pos0_imm + b)) / kpool) <= top_k_blocks) return 1;

    int n_grps = (b + 7) / 8;
    if (top_k_blocks <= 512 && mqsa_ensure_union((size_t)((b + 1) / 2))) {
        if (b >= 64 && gqa == 8 && (32 % kpool) == 0 && rad_mtl_has_nax()) {
            int b_pad = (b + 7) & ~7;
            size_t qh_bytes = (size_t)b_pad * (size_t)n_head * 256u * 2u;
            if (mqsa_ensure_qh(qh_bytes)) {
                MqsaPackQParams pqp{b, b_pad, n_head, n_head_kv};
                const void* pbufs[2] = {q, g_mqsa_qh};
                rad_mtl_dispatch(s, "mtl_nax_qsa_pack_q_f16", (uint32_t)b_pad, (uint32_t)n_head, 1, 64, 1, 1, pbufs, 2, &pqp, sizeof(pqp));
                MqsaTopParams utp{pos0_imm, has_dpos, b, 0, kpool, top_k_blocks, is_tree, 0, 1};
                const void* ubufs[4] = {top_blocks, n_sel, g_mqsa_union, g_mqsa_union_cnt};
                rad_mtl_dispatch(s, "mtl_qsa_group_union8", (uint32_t)n_grps, 1, 1, 256, 1, 1, ubufs, 4, &utp, sizeof(utp));
                MqsaAttnParams ap{pos0_imm, has_dpos, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree, has_anc, 1, 0};
                const void* mbufs[8] = {g_mqsa_qh, kc, vc, anc_buf, g_mqsa_union, g_mqsa_union_cnt, out, dp_buf};
                rad_mtl_dispatch(s, "mtl_nax_qsa_gqa8_dh256_qg8", (uint32_t)n_head_kv, (uint32_t)n_grps, 1, 256, 1, 1, mbufs, 8, &ap, sizeof(ap));
                return 0;
            }
            int n_grps4 = (b + 3) / 4;
            MqsaTopParams utp{pos0_imm, has_dpos, b, 0, kpool, top_k_blocks, is_tree, 0, 1};
            const void* ubufs[4] = {top_blocks, n_sel, g_mqsa_union, g_mqsa_union_cnt};
            rad_mtl_dispatch(s, "mtl_nax_qsa_group_union4", (uint32_t)n_grps4, 1, 1, 128, 1, 1, ubufs, 4, &utp, sizeof(utp));
            MqsaAttnParams ap{pos0_imm, has_dpos, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree, has_anc, 1, 0};
            const void* mbufs[8] = {q, kc, vc, anc_buf, g_mqsa_union, g_mqsa_union_cnt, out, dp_buf};
            rad_mtl_dispatch(s, "mtl_nax_qsa_gqa8_dh256_qg4", (uint32_t)n_head_kv, (uint32_t)n_grps4, 1, 128, 1, 1, mbufs, 8, &ap, sizeof(ap));
            return 0;
        }
        if (b > 16 && gqa == 8 && (32 % kpool) == 0 && rad_mtl_has_nax()) {
            int n_grps2 = (b + 1) / 2;
            MqsaTopParams utp{pos0_imm, has_dpos, b, 0, kpool, top_k_blocks, is_tree, 0, 1};
            const void* ubufs[4] = {top_blocks, n_sel, g_mqsa_union, g_mqsa_union_cnt};
            rad_mtl_dispatch(s, "mtl_nax_qsa_group_union2", (uint32_t)n_grps2, 1, 1, 128, 1, 1, ubufs, 4, &utp, sizeof(utp));
            MqsaAttnParams ap{pos0_imm, has_dpos, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree, has_anc, 1, 0};
            const void* mbufs[8] = {q, kc, vc, anc_buf, g_mqsa_union, g_mqsa_union_cnt, out, dp_buf};
            rad_mtl_dispatch(s, "mtl_nax_qsa_gqa8_dh256_qg2", (uint32_t)n_head_kv, (uint32_t)n_grps2, 1, 128, 1, 1, mbufs, 8, &ap, sizeof(ap));
            return 0;
        }
        MqsaTopParams utp{pos0_imm, has_dpos, b, 0, kpool, top_k_blocks, is_tree, 0, 1};
        const void* ubufs[4] = {top_blocks, n_sel, g_mqsa_union, g_mqsa_union_cnt};
        rad_mtl_dispatch(s, "mtl_qsa_group_union8", (uint32_t)n_grps, 1, 1, 256, 1, 1, ubufs, 4, &utp, sizeof(utp));

        if (b <= 16) {
            int n_splits = (b <= 4) ? 16 : 8;
            size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
            if (!mqsa_ensure_splitk(need_ml, need_ml * 256u)) return 1;
            MqsaAttnParams ap{pos0_imm, has_dpos, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree, has_anc, n_splits, 0};
            const void* bufs[11] = {q, kc, vc, anc_buf, g_mqsa_union, g_mqsa_union_cnt, g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, out, dp_buf};
            rad_mtl_dispatch(s, "mtl_qsa_gqa_f16_union8_dh256", (uint32_t)n_head, (uint32_t)n_grps, (uint32_t)n_splits, 256, 1, 1, bufs, 11, &ap, sizeof(ap));
            const void* rbufs[4] = {g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, out};
            rad_mtl_dispatch(s, "mtl_qsa_reduce_f16", (uint32_t)n_head, (uint32_t)b, 1, 256, 1, 1, rbufs, 4, &ap, sizeof(ap));
            return 0;
        }
        MqsaAttnParams ap{pos0_imm, has_dpos, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree, has_anc, 1, 0};
        if ((32 % kpool) == 0) {
            const void* mbufs[8] = {q, kc, vc, anc_buf, g_mqsa_union, g_mqsa_union_cnt, out, dp_buf};
            rad_mtl_dispatch(s, "mtl_qsa_gqa_f16_union8_mma_dh256", (uint32_t)n_head, (uint32_t)n_grps, 1, 128, 1, 1, mbufs, 8, &ap, sizeof(ap));
        } else {
            const void* bufs[11] = {q, kc, vc, anc_buf, g_mqsa_union, g_mqsa_union_cnt, g_mqsa_dummy, g_mqsa_dummy, g_mqsa_dummy, out, dp_buf};
            rad_mtl_dispatch(s, "mtl_qsa_gqa_f16_union8_dh256", (uint32_t)n_head, (uint32_t)n_grps, 1, 256, 1, 1, bufs, 11, &ap, sizeof(ap));
        }
        return 0;
    }
    return 1;
}

int rad_llm_gqa_qsa_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int kpool, int top_k_blocks, float softcap, int bits, int is_tree
) {
    if (dh != 256 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 || (bits != 3 && bits != 4)) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 8 || kpool < 1 || (16 % kpool) != 0) return 1;
    if (!mqsa_ensure_dummy()) return 1;
    const void* dp_buf = d_pos0 ? (const void*)d_pos0 : g_mqsa_dummy;
    const void* anc_buf = d_tree_anc ? (const void*)d_tree_anc : g_mqsa_dummy;
    int has_dpos = d_pos0 ? 1 : 0;
    int has_anc = d_tree_anc ? 1 : 0;

    if (b == 1) {
        int n_splits = 32;
        size_t need_ml = (size_t)n_head * (size_t)n_splits;
        if (!mqsa_ensure_splitk(need_ml, need_ml * 256u)) return 1;
        MqsaAttnParams ap{pos0_imm, has_dpos, 1, n_head, n_head_kv, 0, kpool, top_k_blocks, softcap, 0, 0, n_splits, bits};
        const void* bufs[9] = {q, k_tq, v_tq, top_blocks, n_sel, g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, dp_buf};
        rad_mtl_dispatch(s, "mtl_qsa_gqa_tq_b1_dh256", (uint32_t)n_head_kv, (uint32_t)n_splits, 1, 256, 1, 1, bufs, 9, &ap, sizeof(ap));
        const void* rbufs[4] = {g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, out};
        rad_mtl_dispatch(s, "mtl_qsa_reduce_tq", (uint32_t)n_head, 1, 1, 32, 1, 1, rbufs, 4, &ap, sizeof(ap));
        return 0;
    }

    if (!has_dpos && b > 16 && ((is_tree ? pos0_imm : (pos0_imm + b)) / kpool) <= top_k_blocks) return 1;

    int n_grps = (b + 7) / 8;
    if (top_k_blocks <= 512 && mqsa_ensure_union((size_t)n_grps)) {
        MqsaTopParams utp{pos0_imm, has_dpos, b, 0, kpool, top_k_blocks, is_tree, 0, 1};
        const void* ubufs[4] = {top_blocks, n_sel, g_mqsa_union, g_mqsa_union_cnt};
        rad_mtl_dispatch(s, "mtl_qsa_group_union8", (uint32_t)n_grps, 1, 1, 256, 1, 1, ubufs, 4, &utp, sizeof(utp));

        if (b <= 16) {
            int n_splits = (b <= 4) ? 16 : 8;
            size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
            if (!mqsa_ensure_splitk(need_ml, need_ml * 256u)) return 1;
            MqsaAttnParams ap{pos0_imm, has_dpos, b, n_head, n_head_kv, 0, kpool, top_k_blocks, softcap, is_tree, has_anc, n_splits, bits};
            const void* bufs[11] = {q, k_tq, v_tq, anc_buf, g_mqsa_union, g_mqsa_union_cnt, g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, out, dp_buf};
            rad_mtl_dispatch(s, "mtl_qsa_gqa_tq_union8_dh256", (uint32_t)n_head, (uint32_t)n_grps, (uint32_t)n_splits, 256, 1, 1, bufs, 11, &ap, sizeof(ap));
            const void* rbufs[4] = {g_mqsa_sk_m, g_mqsa_sk_l, g_mqsa_sk_o, out};
            rad_mtl_dispatch(s, "mtl_qsa_reduce_tq", (uint32_t)n_head, (uint32_t)b, 1, 32, 1, 1, rbufs, 4, &ap, sizeof(ap));
            return 0;
        }
        MqsaAttnParams ap{pos0_imm, has_dpos, b, n_head, n_head_kv, 0, kpool, top_k_blocks, softcap, is_tree, has_anc, 1, bits};
        const void* bufs[11] = {q, k_tq, v_tq, anc_buf, g_mqsa_union, g_mqsa_union_cnt, g_mqsa_dummy, g_mqsa_dummy, g_mqsa_dummy, out, dp_buf};
        rad_mtl_dispatch(s, "mtl_qsa_gqa_tq_union8_dh256", (uint32_t)n_head, (uint32_t)n_grps, 1, 256, 1, 1, bufs, 11, &ap, sizeof(ap));
        return 0;
    }
    return 1;
}

}
