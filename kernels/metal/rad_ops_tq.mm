#import <Foundation/Foundation.h>
#include <stdint.h>

typedef void* hipStream_t;

extern "C" void rad_mtl_dispatch(
    hipStream_t s,
    const char* name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t lx, uint32_t ly, uint32_t lz,
    const void* const* bufs, int nbuf,
    const void* params, size_t psz);

struct TqStoreParams {
    int b_cnt;
    int n_head_kv;
    int dh;
    int bits;
};

struct TqDecodeParams {
    int seq_len;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
};

struct TqBatchParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
    int is_tree;
    int has_anc;
};

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);
extern "C" int hipStreamSynchronize(hipStream_t s);

struct TqBatchSplitParams {
    int pos0;
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
    int is_tree;
    int has_anc;
    int n_splits;
};

static void* g_mtl_tq_sk_m = nullptr;
static void* g_mtl_tq_sk_l = nullptr;
static void* g_mtl_tq_sk_o = nullptr;
static size_t g_mtl_tq_sk_cap_ml = 0;
static size_t g_mtl_tq_sk_cap_o = 0;

static void ensure_mtl_tq_splitk(hipStream_t s, size_t need_ml, size_t need_o) {
    if (need_ml > g_mtl_tq_sk_cap_ml || need_o > g_mtl_tq_sk_cap_o) {
        (void)hipStreamSynchronize(s);
    }
    if (need_ml > g_mtl_tq_sk_cap_ml) {
        if (g_mtl_tq_sk_m) hipFree(g_mtl_tq_sk_m);
        if (g_mtl_tq_sk_l) hipFree(g_mtl_tq_sk_l);
        size_t alloc_ml = need_ml < (1024ULL * 16ULL) ? (1024ULL * 16ULL) : need_ml;
        hipMalloc(&g_mtl_tq_sk_m, alloc_ml * sizeof(float));
        hipMalloc(&g_mtl_tq_sk_l, alloc_ml * sizeof(float));
        g_mtl_tq_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_mtl_tq_sk_cap_o) {
        if (g_mtl_tq_sk_o) hipFree(g_mtl_tq_sk_o);
        size_t alloc_o = need_o < (1024ULL * 16ULL * 256ULL) ? (1024ULL * 16ULL * 256ULL) : need_o;
        hipMalloc(&g_mtl_tq_sk_o, alloc_o * sizeof(float));
        g_mtl_tq_sk_cap_o = alloc_o;
    }
}

struct TqDequantParams {
    int k_start;
    int k_end;
    int n_head_kv;
    int dh;
    int bits;
};

static void* g_mtl_tq_dq_k = nullptr;
static void* g_mtl_tq_dq_v = nullptr;
static size_t g_mtl_tq_dq_cap = 0;

static bool ensure_mtl_tq_dequant_f16(hipStream_t s, size_t need_elems) {
    const size_t max_e = 131072ULL * 4ULL * 256ULL;
    if (need_elems > max_e) return false;
    if (need_elems > g_mtl_tq_dq_cap) {
        (void)hipStreamSynchronize(s);
        if (g_mtl_tq_dq_k) { hipFree(g_mtl_tq_dq_k); g_mtl_tq_dq_k = nullptr; }
        if (g_mtl_tq_dq_v) { hipFree(g_mtl_tq_dq_v); g_mtl_tq_dq_v = nullptr; }
        size_t grow = g_mtl_tq_dq_cap ? (g_mtl_tq_dq_cap * 2ULL) : (16384ULL * 2ULL * 256ULL);
        g_mtl_tq_dq_cap = 0;
        size_t alloc_e = need_elems > grow ? need_elems : grow;
        if (alloc_e > max_e) alloc_e = max_e;
        if (hipMalloc(&g_mtl_tq_dq_k, alloc_e * sizeof(uint16_t)) != 0) {
            g_mtl_tq_dq_k = nullptr;
            return false;
        }
        if (hipMalloc(&g_mtl_tq_dq_v, alloc_e * sizeof(uint16_t)) != 0) {
            hipFree(g_mtl_tq_dq_k);
            g_mtl_tq_dq_k = nullptr;
            g_mtl_tq_dq_v = nullptr;
            return false;
        }
        g_mtl_tq_dq_cap = alloc_e;
    }
    return g_mtl_tq_dq_k != nullptr && g_mtl_tq_dq_v != nullptr;
}

extern "C" int rad_llm_gqa_prefill(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const int* d_attn_mask, float* out, int pos0, int b, int n_head,
    int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask
);

struct TqCompactParams {
    int pos0;
    int n_head_kv;
    int kw;
    int vw;
    int n_acc;
};

extern "C" {

int rad_llm_tq_store_kv(
    hipStream_t s, const float* k_in, const float* v_in,
    uint32_t* k_tq, uint32_t* v_tq, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int bits
) {
    TqStoreParams p{b, n_head_kv, dh, bits};
    const void* bufs[5] = {k_in, v_in, k_tq, v_tq, d_kv_pos};
    rad_mtl_dispatch(s, "mtl_llm_tq_store_kv", (uint32_t)n_head_kv, (uint32_t)b, 1, 32, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_gqa_batch_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
);

int rad_llm_gqa_decode_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    float* out, int seq_len, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int bits
) {
    int eff_len = (swa_window > 0 && seq_len > swa_window) ? swa_window : seq_len;
    if (eff_len >= 256 && n_head >= n_head_kv && (n_head % n_head_kv) == 0 && (dh == 64 || dh == 128 || dh == 256)) {
        return rad_llm_gqa_batch_tq(s, q, k_tq, v_tq, nullptr, out, seq_len - 1, 1, n_head, n_head_kv, dh, swa_window, softcap, bits, 0);
    }
    TqDecodeParams p{seq_len, n_head, n_head_kv, dh, swa_window, softcap, bits};
    const void* bufs[4] = {q, k_tq, v_tq, out};
    rad_mtl_dispatch(s, "mtl_llm_gqa_decode_tq", (uint32_t)n_head, 1, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_llm_gqa_batch_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
) {
    int gqa = n_head / n_head_kv;
    int end_all = pos0 + b;
    if (is_tree == 0 && b >= 64 && end_all <= 131072 && (dh == 64 || dh == 128 || dh == 256)) {
        size_t need_elems = (size_t)end_all * (size_t)n_head_kv * (size_t)dh;
        if (ensure_mtl_tq_dequant_f16(s, need_elems)) {
            int k_start = (swa_window > 0 && pos0 + 1 > swa_window) ? ((pos0 + 1 - swa_window) & ~15) : 0;
            int n_tok = end_all - k_start;
            TqDequantParams dp{k_start, end_all, n_head_kv, dh, bits};
            const void* dbufs[4] = {k_tq, v_tq, g_mtl_tq_dq_k, g_mtl_tq_dq_v};
            rad_mtl_dispatch(s, "mtl_llm_tq_dequant_kv_f16", (uint32_t)n_tok, (uint32_t)n_head_kv, 1, 32, 1, 1, dbufs, 4, &dp, sizeof(dp));
            return rad_llm_gqa_prefill(
                s, q, (const uint16_t*)g_mtl_tq_dq_k, (const uint16_t*)g_mtl_tq_dq_v,
                nullptr, out, pos0, b, n_head, n_head_kv, dh, end_all, swa_window, softcap, 0
            );
        }
    }
    int span = pos0 + b;
    if (swa_window > 0 && span > swa_window) span = swa_window;
    if (span >= 256 && b <= 32 && (dh == 64 || dh == 128 || dh == 256)) {
        int n_splits = (span >= 16384 && b <= 8) ? 128 : ((span >= 8192 && b <= 16) ? 64 : (span >= 2048 ? 32 : (span >= 512 ? 16 : 8)));
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        ensure_mtl_tq_splitk(s, need_ml, need_ml * (size_t)dh);
        uint32_t ny_s = (uint32_t)((gqa * b + 7) / 8);
        TqBatchSplitParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, bits, is_tree, d_tree_anc != nullptr ? 1 : 0, n_splits};
        const void* b1[7] = {q, k_tq, v_tq, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, g_mtl_tq_sk_m, g_mtl_tq_sk_l, g_mtl_tq_sk_o};
        rad_mtl_dispatch(s, "mtl_llm_gqa_batch_tq_splitk", (uint32_t)n_head_kv, ny_s, (uint32_t)n_splits, 256, 1, 1, b1, 7, &p, sizeof(p));
        const void* b2[4] = {g_mtl_tq_sk_m, g_mtl_tq_sk_l, g_mtl_tq_sk_o, out};
        rad_mtl_dispatch(s, "mtl_llm_gqa_tq_splitk_reduce", (uint32_t)n_head, (uint32_t)b, 1, 128, 1, 1, b2, 4, &p, sizeof(p));
        return 0;
    }
    uint32_t ny = (uint32_t)((gqa * b + 7) / 8);
    TqBatchParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, bits, is_tree, d_tree_anc != nullptr ? 1 : 0};
    const void* bufs[5] = {q, k_tq, v_tq, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, out};
    rad_mtl_dispatch(s, "mtl_llm_gqa_batch_tq", (uint32_t)n_head_kv, ny, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_llm_gqa_batch_tq_dpos(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
) {
    int pos0 = d_pos0 ? d_pos0[0] : 0;
    return rad_llm_gqa_batch_tq(s, q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, bits, is_tree);
}

struct TqDecodeMultiParams {
    int b_cnt;
    int n_head;
    int n_head_kv;
    int dh;
    int swa_window;
    float softcap;
    int bits;
};

int rad_llm_tq_compact_tree(
    hipStream_t s, uint32_t* k_tq, uint32_t* v_tq, const int* d_path,
    int pos0, int n_head_kv, int dh, int bits, int n_acc
) {
    int kw = 1 + (dh >> 5) * (bits + 1);
    int vw = 1 + (dh >> 5) * bits;
    TqCompactParams p{pos0, n_head_kv, kw, vw, n_acc};
    const void* bufs[3] = {k_tq, v_tq, d_path};
    rad_mtl_dispatch(s, "mtl_llm_tq_compact_tree", (uint32_t)n_head_kv, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_llm_tq_store_kv_multi(
    hipStream_t s, const float* k_in, const float* v_in,
    uint32_t* const* k_ptrs, uint32_t* const* v_ptrs, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int bits
) {
    if (b <= 0 || b > 16 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    size_t kv_stride = (size_t)n_head_kv * (size_t)dh;
    for (int off = 0; off < b; off += 8) {
        int nb = (b - off > 8) ? 8 : (b - off);
        const void* bufs[19] = {
            k_in + (size_t)off * kv_stride,
            v_in + (size_t)off * kv_stride,
            d_kv_pos + off,
            k_ptrs[off + 0],
            k_ptrs[off + (nb > 1 ? 1 : 0)],
            k_ptrs[off + (nb > 2 ? 2 : 0)],
            k_ptrs[off + (nb > 3 ? 3 : 0)],
            k_ptrs[off + (nb > 4 ? 4 : 0)],
            k_ptrs[off + (nb > 5 ? 5 : 0)],
            k_ptrs[off + (nb > 6 ? 6 : 0)],
            k_ptrs[off + (nb > 7 ? 7 : 0)],
            v_ptrs[off + 0],
            v_ptrs[off + (nb > 1 ? 1 : 0)],
            v_ptrs[off + (nb > 2 ? 2 : 0)],
            v_ptrs[off + (nb > 3 ? 3 : 0)],
            v_ptrs[off + (nb > 4 ? 4 : 0)],
            v_ptrs[off + (nb > 5 ? 5 : 0)],
            v_ptrs[off + (nb > 6 ? 6 : 0)],
            v_ptrs[off + (nb > 7 ? 7 : 0)],
        };
        TqStoreParams p{nb, n_head_kv, dh, bits};
        rad_mtl_dispatch(s, "mtl_llm_tq_store_kv_multi8", (uint32_t)n_head_kv, (uint32_t)nb, 1, 32, 1, 1, bufs, 19, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_gqa_decode_tq_multi(
    hipStream_t s, const float* q,
    const uint32_t* const* k_ptrs, const uint32_t* const* v_ptrs,
    float* out, const int* d_kv_pos, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits
) {
    if (b <= 0 || b > 16 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    size_t q_stride = (size_t)n_head * (size_t)dh;
    for (int off = 0; off < b; off += 8) {
        int nb = (b - off > 8) ? 8 : (b - off);
        const void* bufs[19] = {
            q + (size_t)off * q_stride,
            out + (size_t)off * q_stride,
            d_kv_pos + off,
            k_ptrs[off + 0],
            k_ptrs[off + (nb > 1 ? 1 : 0)],
            k_ptrs[off + (nb > 2 ? 2 : 0)],
            k_ptrs[off + (nb > 3 ? 3 : 0)],
            k_ptrs[off + (nb > 4 ? 4 : 0)],
            k_ptrs[off + (nb > 5 ? 5 : 0)],
            k_ptrs[off + (nb > 6 ? 6 : 0)],
            k_ptrs[off + (nb > 7 ? 7 : 0)],
            v_ptrs[off + 0],
            v_ptrs[off + (nb > 1 ? 1 : 0)],
            v_ptrs[off + (nb > 2 ? 2 : 0)],
            v_ptrs[off + (nb > 3 ? 3 : 0)],
            v_ptrs[off + (nb > 4 ? 4 : 0)],
            v_ptrs[off + (nb > 5 ? 5 : 0)],
            v_ptrs[off + (nb > 6 ? 6 : 0)],
            v_ptrs[off + (nb > 7 ? 7 : 0)],
        };
        TqDecodeMultiParams p{nb, n_head, n_head_kv, dh, swa_window, softcap, bits};
        rad_mtl_dispatch(s, "mtl_llm_gqa_decode_tq_multi8", (uint32_t)n_head, (uint32_t)nb, 1, 128, 1, 1, bufs, 19, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_kv_store_f16_multi(
    hipStream_t s, const float* k_in, const float* v_in,
    uint16_t* const* k_ptrs, uint16_t* const* v_ptrs, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int max_ctx
) {
    if (b <= 0 || b > 16) return -1;
    size_t kv_stride = (size_t)n_head_kv * (size_t)dh;
    struct { int b_cnt; int n_head_kv; int dh; int max_ctx; } p{0, n_head_kv, dh, max_ctx};
    for (int off = 0; off < b; off += 8) {
        int nb = (b - off > 8) ? 8 : (b - off);
        const void* bufs[19] = {
            k_in + (size_t)off * kv_stride,
            v_in + (size_t)off * kv_stride,
            d_kv_pos + off,
            k_ptrs[off + 0],
            k_ptrs[off + (nb > 1 ? 1 : 0)],
            k_ptrs[off + (nb > 2 ? 2 : 0)],
            k_ptrs[off + (nb > 3 ? 3 : 0)],
            k_ptrs[off + (nb > 4 ? 4 : 0)],
            k_ptrs[off + (nb > 5 ? 5 : 0)],
            k_ptrs[off + (nb > 6 ? 6 : 0)],
            k_ptrs[off + (nb > 7 ? 7 : 0)],
            v_ptrs[off + 0],
            v_ptrs[off + (nb > 1 ? 1 : 0)],
            v_ptrs[off + (nb > 2 ? 2 : 0)],
            v_ptrs[off + (nb > 3 ? 3 : 0)],
            v_ptrs[off + (nb > 4 ? 4 : 0)],
            v_ptrs[off + (nb > 5 ? 5 : 0)],
            v_ptrs[off + (nb > 6 ? 6 : 0)],
            v_ptrs[off + (nb > 7 ? 7 : 0)],
        };
        p.b_cnt = nb;
        rad_mtl_dispatch(s, "mtl_llm_kv_store_f16_multi8", (uint32_t)n_head_kv, (uint32_t)nb, 1, 32, 1, 1, bufs, 19, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_gqa_decode_f16_multi(
    hipStream_t s, const float* q,
    const uint16_t* const* k_ptrs, const uint16_t* const* v_ptrs,
    float* out, const int* d_kv_pos, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    if (b <= 0 || b > 16 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    size_t q_stride = (size_t)n_head * (size_t)dh;
    struct { int b_cnt; int n_head; int n_head_kv; int dh; int max_ctx; int swa_window; float softcap; } p{0, n_head, n_head_kv, dh, max_ctx, swa_window, softcap};
    for (int off = 0; off < b; off += 8) {
        int nb = (b - off > 8) ? 8 : (b - off);
        const void* bufs[19] = {
            q + (size_t)off * q_stride,
            out + (size_t)off * q_stride,
            d_kv_pos + off,
            k_ptrs[off + 0],
            k_ptrs[off + (nb > 1 ? 1 : 0)],
            k_ptrs[off + (nb > 2 ? 2 : 0)],
            k_ptrs[off + (nb > 3 ? 3 : 0)],
            k_ptrs[off + (nb > 4 ? 4 : 0)],
            k_ptrs[off + (nb > 5 ? 5 : 0)],
            k_ptrs[off + (nb > 6 ? 6 : 0)],
            k_ptrs[off + (nb > 7 ? 7 : 0)],
            v_ptrs[off + 0],
            v_ptrs[off + (nb > 1 ? 1 : 0)],
            v_ptrs[off + (nb > 2 ? 2 : 0)],
            v_ptrs[off + (nb > 3 ? 3 : 0)],
            v_ptrs[off + (nb > 4 ? 4 : 0)],
            v_ptrs[off + (nb > 5 ? 5 : 0)],
            v_ptrs[off + (nb > 6 ? 6 : 0)],
            v_ptrs[off + (nb > 7 ? 7 : 0)],
        };
        p.b_cnt = nb;
        rad_mtl_dispatch(s, "mtl_llm_gqa_decode_f16_multi8", (uint32_t)n_head, (uint32_t)nb, 1, 128, 1, 1, bufs, 19, &p, sizeof(p));
    }
    return 0;
}

int rad_llm_qsa_prep(
    hipStream_t, const float*, const float*, const float*, const float*,
    uint16_t*, uint16_t*, uint16_t*, const int*, const int*,
    int, int, int, int, int, int, float, float, int, float
) { return 1; }

int rad_llm_qsa_select_top(
    hipStream_t, const uint16_t*, const uint16_t*, const int*, int,
    int, int, int, int, int, int, int, int*, int*
) { return 1; }

int rad_llm_gqa_qsa_f16(
    hipStream_t, const float*, const uint16_t*, const uint16_t*,
    const uint64_t*, const int*, const int*, float*,
    const int*, int, int, int, int, int, int, int, int, float, int
) { return 1; }

int rad_llm_gqa_qsa_tq(
    hipStream_t, const float*, const uint32_t*, const uint32_t*,
    const uint64_t*, const int*, const int*, float*,
    const int*, int, int, int, int, int, int, int, float, int, int
) { return 1; }

}
