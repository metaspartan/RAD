#include "rad_metal_rt.h"
#include <stdint.h>

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);
extern "C" void* rad_mtl_alloc_xf16_for_f32(const void* xq, const float* x, int k, int b);

static inline uint32_t ubt_cdiv(int a, int b) {
    return (uint32_t)((a + b - 1) / b);
}

struct UbtGqaTreeParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int has_anc;
    int n_splits;
};

static void* g_mtl_ubt_sk_m = nullptr;
static void* g_mtl_ubt_sk_l = nullptr;
static void* g_mtl_ubt_sk_o = nullptr;
static size_t g_mtl_ubt_sk_cap_ml = 0;
static size_t g_mtl_ubt_sk_cap_o = 0;

static void ensure_mtl_ubt_splitk(size_t need_ml, size_t need_o) {
    if (need_ml > g_mtl_ubt_sk_cap_ml) {
        if (g_mtl_ubt_sk_m) hipFree(g_mtl_ubt_sk_m);
        if (g_mtl_ubt_sk_l) hipFree(g_mtl_ubt_sk_l);
        size_t alloc_ml = need_ml < (32ULL * 32ULL * 16ULL) ? (32ULL * 32ULL * 16ULL) : need_ml;
        hipMalloc(&g_mtl_ubt_sk_m, alloc_ml * sizeof(float));
        hipMalloc(&g_mtl_ubt_sk_l, alloc_ml * sizeof(float));
        g_mtl_ubt_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_mtl_ubt_sk_cap_o) {
        if (g_mtl_ubt_sk_o) hipFree(g_mtl_ubt_sk_o);
        size_t alloc_o = need_o < (32ULL * 32ULL * 16ULL * 256ULL) ? (32ULL * 32ULL * 16ULL * 256ULL) : need_o;
        hipMalloc(&g_mtl_ubt_sk_o, alloc_o * sizeof(float));
        g_mtl_ubt_sk_cap_o = alloc_o;
    }
}

struct UbtKvCompactParams {
    int pos0;
    int n_head_kv;
    int dh;
    int n_acc;
};

struct UbtGdnConvParams {
    int conv_dim;
    int d_conv;
    int b_cnt;
};

struct UbtGdnRecurParams {
    int n_k_heads;
    int n_v_heads;
    int head_dim;
    int b_cnt;
    float eps;
};

struct UbtTopkParams {
    int vocab_size;
};

extern "C" {

int rad_llm_gqa_tree(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    (void)max_ctx;
    int gqa = n_head / n_head_kv;
    uint32_t ny = ubt_cdiv(gqa * b, 8);
    int span = pos0 + b;
    if (swa_window > 0 && span > swa_window) span = swa_window;
    if (rad_mtl_has_nax() && dh == 128 && span >= 16) {
        uint32_t ny_nax = ubt_cdiv(gqa * b, 32);
        if (span >= 128 && (uint32_t)n_head_kv * ny_nax < 32u) {
            int n_splits = (span >= 1024) ? 8 : (span >= 384 ? 4 : 2);
            size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
            ensure_mtl_ubt_splitk(need_ml, need_ml * 128u);
            UbtGqaTreeParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, d_tree_anc != nullptr ? 1 : 0, n_splits};
            const void* b1[7] = {q, kc, vc, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o};
            rad_mtl_dispatch(s, "mtl_nax_llm_gqa_tree_d128_splitk", (uint32_t)n_head_kv, ny_nax, (uint32_t)n_splits, 128, 1, 1, b1, 7, &p, sizeof(p));
            const void* b2[4] = {g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o, out};
            rad_mtl_dispatch(s, "mtl_llm_gqa_tree_splitk_reduce", (uint32_t)n_head, (uint32_t)b, 1, 128, 1, 1, b2, 4, &p, sizeof(p));
            return 0;
        }
        UbtGqaTreeParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, d_tree_anc != nullptr ? 1 : 0, 1};
        const void* bufs[5] = {q, kc, vc, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, out};
        rad_mtl_dispatch(s, "mtl_nax_llm_gqa_tree_d128", (uint32_t)n_head_kv, ny_nax, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    if (rad_mtl_has_nax() && dh == 256 && span >= 64) {
        uint32_t ny_nax = ubt_cdiv(gqa * b, 32);
        if (span >= 128 && (uint32_t)n_head_kv * ny_nax < 32u) {
            int n_splits = (span >= 1024) ? 16 : (span >= 512 ? 8 : 4);
            size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
            ensure_mtl_ubt_splitk(need_ml, need_ml * 256u);
            UbtGqaTreeParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, d_tree_anc != nullptr ? 1 : 0, n_splits};
            const void* b1[7] = {q, kc, vc, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o};
            rad_mtl_dispatch(s, "mtl_nax_llm_gqa_tree_d256_splitk", (uint32_t)n_head_kv, ny_nax, (uint32_t)n_splits, 128, 1, 1, b1, 7, &p, sizeof(p));
            const void* b2[4] = {g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o, out};
            rad_mtl_dispatch(s, "mtl_llm_gqa_tree_splitk_reduce", (uint32_t)n_head, (uint32_t)b, 1, 256, 1, 1, b2, 4, &p, sizeof(p));
            return 0;
        }
        UbtGqaTreeParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, d_tree_anc != nullptr ? 1 : 0, 1};
        const void* bufs[5] = {q, kc, vc, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, out};
        rad_mtl_dispatch(s, "mtl_nax_llm_gqa_tree_d256", (uint32_t)n_head_kv, ny_nax, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    if (span >= 48 && (uint32_t)n_head_kv * ny < 48u && dh <= 256) {
        int n_splits = (span >= 1024 && (uint32_t)n_head_kv * ny <= 24u) ? 16 : (span >= 256 ? 8 : 4);
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        ensure_mtl_ubt_splitk(need_ml, need_ml * (size_t)dh);
        UbtGqaTreeParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, d_tree_anc != nullptr ? 1 : 0, n_splits};
        const void* b1[7] = {q, kc, vc, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o};
        rad_mtl_dispatch(s, "mtl_llm_gqa_tree_splitk", (uint32_t)n_head_kv, ny, (uint32_t)n_splits, 256, 1, 1, b1, 7, &p, sizeof(p));
        const void* b2[4] = {g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o, out};
        uint32_t rtpb = (uint32_t)(dh <= 64 ? 64 : (dh <= 128 ? 128 : 256));
        rad_mtl_dispatch(s, "mtl_llm_gqa_tree_splitk_reduce", (uint32_t)n_head, (uint32_t)b, 1, rtpb, 1, 1, b2, 4, &p, sizeof(p));
        return 0;
    }
    UbtGqaTreeParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, d_tree_anc != nullptr ? 1 : 0, 1};
    const void* bufs[5] = {q, kc, vc, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, out};
    if (rad_mtl_has_nax() && dh == 256 && (pos0 + b) >= 64) {
        uint32_t ny_nax = ubt_cdiv(gqa * b, 32);
        rad_mtl_dispatch(s, "mtl_nax_llm_gqa_tree_d256", (uint32_t)n_head_kv, ny_nax, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_llm_gqa_tree", (uint32_t)n_head_kv, ny, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_gqa_tree_dpos(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    if (!d_pos0 || dh <= 0 || dh > 256) {
        int pos0 = d_pos0 ? d_pos0[0] : 0;
        return rad_llm_gqa_tree(s, q, kc, vc, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
    }
    int gqa = n_head / n_head_kv;
    uint32_t ny = ubt_cdiv(gqa * b, 8);
    int n_splits = 8;
    size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
    ensure_mtl_ubt_splitk(need_ml, need_ml * (size_t)dh);
    UbtGqaTreeParams p{0, b, n_head, n_head_kv, dh, swa_window, softcap, d_tree_anc != nullptr ? 1 : 0, n_splits};
    const void* b1[8] = {q, kc, vc, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, d_pos0, g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o};
    rad_mtl_dispatch(s, "mtl_llm_gqa_tree_splitk_dpos", (uint32_t)n_head_kv, ny, (uint32_t)n_splits, 256, 1, 1, b1, 8, &p, sizeof(p));
    const void* b2[4] = {g_mtl_ubt_sk_m, g_mtl_ubt_sk_l, g_mtl_ubt_sk_o, out};
    uint32_t rtpb = (uint32_t)(dh <= 64 ? 64 : (dh <= 128 ? 128 : 256));
    rad_mtl_dispatch(s, "mtl_llm_gqa_tree_splitk_reduce", (uint32_t)n_head, (uint32_t)b, 1, rtpb, 1, 1, b2, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_kv_compact_tree(
    hipStream_t s, uint16_t* kc, uint16_t* vc, const int* d_path,
    int pos0, int max_ctx, int n_head_kv, int dh, int n_acc
) {
    (void)max_ctx;
    UbtKvCompactParams p{pos0, n_head_kv, dh, n_acc};
    const void* bufs[3] = {kc, vc, d_path};
    uint32_t tpb = (uint32_t)(dh < 256 ? dh : 256);
    rad_mtl_dispatch(s, "mtl_llm_kv_compact_tree", (uint32_t)n_head_kv, 1, 1, tpb, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_gdn_conv_silu_tree(
    hipStream_t s, const float* qkv, const float* conv_w, const float* conv_state,
    const int* d_tree_parent, float* qkv_out, int conv_dim, int d_conv, int b
) {
    UbtGdnConvParams p{conv_dim, d_conv, b};
    const void* bufs[5] = {qkv, conv_w, conv_state, d_tree_parent, qkv_out};
    rad_mtl_dispatch(s, "mtl_llm_gdn_conv_silu_tree", ubt_cdiv(conv_dim, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

static inline int ubt_mtl_gdn_state_f16() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_GDN_STATE_F16");
        v = (ev && ev[0] == '0') ? 0 : 1;
    }
    return v;
}

int rad_llm_gdn_recur_tree(
    hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* ssm_state, float* tree_ssm, const int* d_tree_parent,
    float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps
) {
    if (head_dim < 0) return 1;
    int hd_arg = (head_dim == 128 && ubt_mtl_gdn_state_f16()) ? -128 : head_dim;
    UbtGdnRecurParams p{n_k_heads, n_v_heads, hd_arg, b, eps};
    if (head_dim == 128) {
        const void* bf[11] = {qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent, out};
        rad_mtl_dispatch(s, "mtl_llm_gdn_recur_norm_gate_tree_128", (uint32_t)n_v_heads, 1, 1, 512, 1, 1, bf, 11, &p, sizeof(p));
        return 0;
    }
    const void* b1[9] = {qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, tree_ssm, d_tree_parent, out};
    rad_mtl_dispatch(s, "mtl_llm_gdn_recur_tree", ubt_cdiv(head_dim, 32), (uint32_t)n_v_heads, 1, 128, 1, 1, b1, 9, &p, sizeof(p));
    const void* b2[3] = {out, z, ssm_norm};
    rad_mtl_dispatch(s, "mtl_llm_gdn_norm_gate_tree", (uint32_t)n_v_heads, (uint32_t)b, 1, 32, 1, 1, b2, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_gdn_commit_path(
    hipStream_t s, const float* qkv_raw, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const int* d_path,
    float* conv_state, float* ssm_state,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_acc, float eps
) {
    UbtGdnConvParams pc{conv_dim, d_conv, n_acc};
    const void* b1[3] = {qkv_raw, d_path, conv_state};
    rad_mtl_dispatch(s, "mtl_llm_gdn_commit_conv", ubt_cdiv(conv_dim, 256), 1, 1, 256, 1, 1, b1, 3, &pc, sizeof(pc));
    int hd_arg = (head_dim == 128 && ubt_mtl_gdn_state_f16()) ? -128 : head_dim;
    UbtGdnRecurParams pr{n_k_heads, n_v_heads, hd_arg, n_acc, eps};
    const void* b2[7] = {qkv_conv, alpha, beta, ssm_a, ssm_dt, d_path, ssm_state};
    if (head_dim == 128) {
        rad_mtl_dispatch(s, "mtl_llm_gdn_commit_ssm_128", (uint32_t)n_v_heads, 1, 1, 512, 1, 1, b2, 7, &pr, sizeof(pr));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_llm_gdn_commit_ssm", ubt_cdiv(head_dim, 32), (uint32_t)n_v_heads, 1, 128, 1, 1, b2, 7, &pr, sizeof(pr));
    return 0;
}

int rad_llm_topk64_rows(
    hipStream_t s, const float* logits, float* out_vals, int* out_ids, int vocab_size, int n_rows
) {
    UbtTopkParams p{vocab_size};
    const void* bufs[3] = {logits, out_vals, out_ids};
    rad_mtl_dispatch(s, "mtl_llm_topk64_rows", (uint32_t)n_rows, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_silu(hipStream_t s, float* x, int n) {
    UbtTopkParams p{n};
    const void* bufs[1] = {x};
    rad_mtl_dispatch(s, "mtl_llm_silu", ubt_cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 1, &p, sizeof(p));
    return 0;
}

struct UbtGdnMulti8Host {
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

int rad_llm_gdn_recur_chain_multi_roll(
    hipStream_t, const float*, const float*, const float*, const float*, const int*, const int*,
    const float*, const float*, float*, const float*, const float*, const float*,
    const float*, const float*, const float*, float* const*, float* const*, const int*, const int*,
    float*, int, int, int, int, int, int, float);

int rad_llm_gdn_recur_chain_multi(hipStream_t s, const float* qkv_raw, const float* conv_w, float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* lengths, float* out, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps) {
    return rad_llm_gdn_recur_chain_multi_roll(
        s, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        qkv_raw, conv_w, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm,
        conv_ptrs, ssm_ptrs, offsets, lengths, out, conv_dim, d_conv, n_k_heads, n_v_heads, head_dim, n_users, eps);
}

struct UbtGdnConvRollParams {
    int conv_dim4;
    int b_cnt;
    int has_prev;
};

struct UbtGdnRecurRollParams {
    int n_k_heads;
    int n_v_heads;
    int head_dim;
    int b_cnt;
    int has_prev;
    float eps;
};

int rad_llm_gdn_recur_tree_roll(
    hipStream_t s,
    const float* prev_qkv_raw, const float* prev_qkv_conv, const float* prev_alpha, const float* prev_beta,
    const int* d_prev_path, const int* d_prev_nacc,
    const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* tree_ssm,
    const int* d_tree_parent, float* out,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int b, float eps)
{
    if ((head_dim != 128 && head_dim != -128) || d_conv != 4 || (conv_dim & 3) != 0 || b <= 0 || b > 64 || !out) return 1;
    void* out_dst = (void*)out;
    int out_f16 = 0;
    if (head_dim == -128) {
        if (b < 2 || !rad_mtl_has_nax()) return 1;
        out_dst = rad_mtl_alloc_xf16_for_f32(out, nullptr, n_v_heads * 128, b);
        if (!out_dst) return 1;
        out_f16 = 2;
    }
    int has_prev = (prev_qkv_raw && prev_qkv_conv && prev_alpha && prev_beta && d_prev_path && d_prev_nacc) ? 1 : 0;
    int cd4 = conv_dim >> 2;
    UbtGdnConvRollParams pc{cd4, b, has_prev};
    const void* bc[8] = {
        has_prev ? prev_qkv_raw : qkv_raw,
        has_prev ? d_prev_path : d_tree_parent,
        has_prev ? d_prev_nacc : d_tree_parent,
        qkv_raw, conv_w, conv_state, d_tree_parent, qkv_conv
    };
    rad_mtl_dispatch(s, "mtl_llm_gdn_conv_silu_tree_roll_f4", ubt_cdiv(cd4, 128), 1, 1, 128, 1, 1, bc, 8, &pc, sizeof(pc));
    int hd_arg = ubt_mtl_gdn_state_f16() ? -128 : 128;
    UbtGdnRecurRollParams pr{n_k_heads, n_v_heads, hd_arg, b, has_prev | out_f16, eps};
    const void* br[16] = {
        has_prev ? prev_qkv_conv : qkv_conv,
        has_prev ? prev_alpha : alpha,
        has_prev ? prev_beta : beta,
        has_prev ? d_prev_path : d_tree_parent,
        has_prev ? d_prev_nacc : d_tree_parent,
        qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent, out_dst
    };
    rad_mtl_dispatch(s, "mtl_llm_gdn_recur_norm_gate_tree_roll_128", (uint32_t)n_v_heads, 1, 1, 512, 1, 1, br, 16, &pr, sizeof(pr));
    return 0;
}

struct UbtGdnAllHost {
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

int rad_llm_gdn_commit_path_multi(hipStream_t s, const float* qkv_raw, const float* qkv_conv, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* acc_lens, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps) {
    if (head_dim != 128 || d_conv > 8 || n_users <= 0 || n_users > 256) return 1;
    int sf16 = ubt_mtl_gdn_state_f16();
    int max_off = 0;
    int max_acc = 0;
    for (int u = 0; u < n_users; ++u) {
        if (offsets[u] > max_off) max_off = offsets[u];
        if (acc_lens[u] > max_acc) max_acc = acc_lens[u];
    }
    if (n_users >= 2 && max_off < 65535 && max_acc < 65535) {
        UbtGdnAllHost pc{};
        pc.n_users = n_users;
        pc.conv_dim = conv_dim;
        pc.d_conv = d_conv;
        pc.n_k_heads = n_k_heads;
        pc.n_v_heads = n_v_heads;
        pc.has_prev = 0;
        pc.state_f16 = sf16;
        pc.eps = eps;
        for (int u = 0; u < n_users; ++u) {
            pc.off[u] = (uint16_t)offsets[u];
            pc.len[u] = (uint16_t)acc_lens[u];
        }
        rad_mtl_fill_gpu_addrs((const void* const*)conv_ptrs, pc.ptrs, n_users);
        const void* cbufs[1] = {qkv_raw};
        rad_mtl_dispatch_res(s, "mtl_llm_gdn_commit_conv_all256", ubt_cdiv(conv_dim, 256), (uint32_t)n_users, 1, 256, 1, 1, cbufs, 1, &pc, sizeof(pc), (const void* const*)conv_ptrs, n_users, 1);
        rad_mtl_fill_gpu_addrs((const void* const*)ssm_ptrs, pc.ptrs, n_users);
        const void* sbufs[5] = {qkv_conv, alpha, beta, ssm_a, ssm_dt};
        rad_mtl_dispatch_res(s, "mtl_llm_gdn_commit_ssm_all256_128", (uint32_t)n_v_heads, (uint32_t)n_users, 1, 512, 1, 1, sbufs, 5, &pc, sizeof(pc), (const void* const*)ssm_ptrs, n_users, 1);
        return 0;
    }
    for (int u0 = 0; u0 < n_users; u0 += 8) {
        int nb = (n_users - u0 > 8) ? 8 : (n_users - u0);
        UbtGdnMulti8Host p{};
        p.nb = nb;
        p.u_base = u0;
        p.conv_dim = conv_dim;
        p.d_conv = d_conv;
        p.n_k_heads = n_k_heads;
        p.n_v_heads = n_v_heads;
        p.has_prev = 0;
        p.state_f16 = sf16;
        p.eps = eps;
        const void* cbufs[9];
        cbufs[0] = qkv_raw;
        const void* sbufs[13];
        sbufs[0] = qkv_conv;
        sbufs[1] = alpha;
        sbufs[2] = beta;
        sbufs[3] = ssm_a;
        sbufs[4] = ssm_dt;
        for (int i = 0; i < 8; ++i) {
            int ui = u0 + ((i < nb) ? i : 0);
            p.off[i] = (i < nb) ? offsets[ui] : 0;
            p.len[i] = (i < nb) ? acc_lens[ui] : 0;
            cbufs[1 + i] = conv_ptrs[ui];
            sbufs[5 + i] = ssm_ptrs[ui];
        }
        rad_mtl_dispatch(s, "mtl_llm_gdn_commit_conv_multi8", ubt_cdiv(conv_dim, 256), (uint32_t)nb, 1, 256, 1, 1, cbufs, 9, &p, sizeof(p));
        rad_mtl_dispatch(s, "mtl_llm_gdn_commit_ssm_multi8_128", (uint32_t)n_v_heads, (uint32_t)nb, 1, 512, 1, 1, sbufs, 13, &p, sizeof(p));
    }
    return 0;
}

}
