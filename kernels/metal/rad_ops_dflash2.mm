#import "rad_metal_rt.h"
#import "rad_ane.h"
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>

struct GatherFeatsParams { int start_tok; int max_batch; int n_embd; int n_tok; };
struct DsparkFuseParams { int n_embd; int use_softmax; };
struct Df2RopeCtxParams { int pos0; int use_dpos; int max_ctx; int n_head_kv; int dh; float freq_base; int is_swa; int n_tok; };
struct Df2RopeQkParams { int n_users; int K_len; int n_head; int n_head_kv; int dh; float freq_base; int is_multi; };
struct DsparkAttnParams { int n_users; int K_len; int n_head; int n_head_kv; int dh; int swa_window; int is_swa; int max_ctx; int out_q8; int is_multi; };
struct DsparkAttnSplitKParams { int K_len; int n_head; int n_head_kv; int dh; int swa_window; int is_swa; int max_ctx; int out_q8; int n_splits; };
struct VecNParams { int n; };
struct QuantQ8Params { int k; int B; };
struct RmsNormParams { int n; int B; int has_w; float eps; };
struct Df2ConvParams { int n_embd; int block_size; int group_size; int side; int n_tokens; int mode; };
struct Df2QkvParams { int k_dim; int q_dim; int kv_dim; int B; };
struct Df2GuParams { int n_ff; int k_dim; int B; };
struct Df2ProjConvAddParams { int n_embd; int k_dim; int group_size; int side; int B; int block_size; };
struct Df2TopkParams { int vocab_padded; int vocab_unpadded; int n_rows; };
struct Df2SelectParams { int n_users; int K_len; int rank; int has_best_b; float softcap; float evict_alpha; };
struct Df2TreeParams { int K_len; int tree_b; int rank; int has_best_b; float softcap; float evict_alpha; };
struct DsparkInitMultiParams { int n_embd; int n_users; int K_len; };
struct DsparkScatterParams { int n_users; int K_len; int slot; };
struct DsparkMarkovParams { int n_embd; int rank; int mode; int n_users; int K_len; int slot; };
struct VisGemmParams { int N; int K; int B; int has_bias; };
struct VisLnParams { int N; int rows; int has_b; float eps; };
struct VisGeluParams { uint64_t n; };
struct VisLsParams { int N; int rows; };
struct VisAttnParams { int seq_len; int n_head; int dh; };
struct VisMergeParams { int grid_h; int grid_w; int C; };

static inline uint32_t cdiv(int a, int b) { return (uint32_t)((a + b - 1) / b); }

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);

static void* g_df_sk_m = nullptr;
static void* g_df_sk_l = nullptr;
static void* g_df_sk_o = nullptr;
static size_t g_df_sk_cap = 0;

static void ensure_df_splitk(int k_len, int n_head, int n_splits) {
    size_t n = (size_t)k_len * (size_t)n_head * (size_t)n_splits;
    if (n > g_df_sk_cap) {
        size_t alloc = n < (16ULL * 32ULL * 8ULL) ? (16ULL * 32ULL * 8ULL) : n;
        hipMalloc(&g_df_sk_m, alloc * 4u);
        hipMalloc(&g_df_sk_l, alloc * 4u);
        hipMalloc(&g_df_sk_o, alloc * 128u * 4u);
        g_df_sk_cap = alloc;
    }
}

extern "C" {

int rad_gemm_q4_0_sudot4(hipStream_t s, const uint8_t* w, const void* xq, float* y, int n, int k, int b);
void rad_mtl_invalidate_xf16(const void* xq);
void rad_mtl_set_xf16_from_f32(hipStream_t s, const float* x, const void* xq, int k, int b);
void* rad_mtl_alloc_xf16_slot(const void* xq, size_t need);
void* rad_mtl_find_xf16_slot(const void* xq);
void* rad_mtl_cached_bf16_w_f16(const uint16_t* w, size_t n_elems);
int rad_mtl_is_tp_q4(const void* w);
int rad_mtl_has_tp_q4(void);

int rad_gather_dspark_feats_batch(hipStream_t s, const float* bsc_feats, float* dst, int start_tok, int max_batch, int n_embd, int n_tok) {
    const void* bufs[2] = {bsc_feats, dst};
    GatherFeatsParams p{start_tok, max_batch, n_embd, n_tok};
    rad_mtl_dispatch(s, "mtl_gather_dspark_feats_batch", cdiv(n_embd, 256), (uint32_t)n_tok, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_gather_dspark_feats_tree(hipStream_t s, const float* bsc_feats, float* dst, const int* d_path, int max_batch, int n_embd, int n_tok) {
    const void* bufs[3] = {bsc_feats, dst, d_path};
    GatherFeatsParams p{0, max_batch, n_embd, n_tok};
    rad_mtl_dispatch(s, "mtl_gather_dspark_feats_tree", cdiv(n_embd, 256), (uint32_t)n_tok, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_gather_dspark_feats(hipStream_t s, const float* bsc_feats, float* dst, int tok_idx, int max_batch, int n_embd) {
    return rad_gather_dspark_feats_batch(s, bsc_feats, dst, tok_idx, max_batch, n_embd, 1);
}

int rad_dspark_fuse(hipStream_t s, const float* feats, const float* fuse_w, float* out, int n_embd, int use_softmax) {
    const void* bufs[3] = {feats, fuse_w, out};
    DsparkFuseParams p{n_embd, use_softmax};
    rad_mtl_dispatch(s, "mtl_dspark_fuse", cdiv(n_embd, 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_dspark_rope_norm_ctx(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w, uint16_t* kc, uint16_t* vc, const int* d_pos, int max_ctx, int n_head_kv, int dh, float freq_base, int is_swa) {
    const void* bufs[6] = {k_in, v_in, k_norm_w, kc, vc, d_pos};
    Df2RopeCtxParams p{0, 1, max_ctx, n_head_kv, dh, freq_base, is_swa, 1};
    rad_mtl_dispatch(s, "mtl_dflash2_rope_norm_ctx", (uint32_t)n_head_kv, 1, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_dflash2_rope_norm_ctx_batch(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w, uint16_t* kc, uint16_t* vc, int pos0, int max_ctx, int n_head_kv, int dh, float freq_base, int is_swa, int n_tok) {
    const void* bufs[6] = {k_in, v_in, k_norm_w, kc, vc, nullptr};
    Df2RopeCtxParams p{pos0, 0, max_ctx, n_head_kv, dh, freq_base, is_swa, n_tok};
    rad_mtl_dispatch(s, "mtl_dflash2_rope_norm_ctx", (uint32_t)n_head_kv, (uint32_t)n_tok, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_dflash2_rope_norm_ctx_batch_dpos(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w, uint16_t* kc, uint16_t* vc, const int* d_pos0, int max_ctx, int n_head_kv, int dh, float freq_base, int is_swa, int n_tok) {
    const void* bufs[6] = {k_in, v_in, k_norm_w, kc, vc, d_pos0};
    Df2RopeCtxParams p{0, 1, max_ctx, n_head_kv, dh, freq_base, is_swa, n_tok};
    rad_mtl_dispatch(s, "mtl_dflash2_rope_norm_ctx", (uint32_t)n_head_kv, (uint32_t)n_tok, 1, 32, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_dflash2_rope_norm_ctx_multi(hipStream_t s, const float* k_in, const float* v_in, const float* k_norm_w, uint16_t* kc_pool, uint16_t* vc_pool, const int* d_seq, const int* d_pos, int max_ctx, int n_head_kv, int dh, float freq_base, int is_swa, int n_tok) {
    const void* bufs[7] = {k_in, v_in, k_norm_w, kc_pool, vc_pool, d_seq, d_pos};
    Df2RopeCtxParams p{0, 1, max_ctx, n_head_kv, dh, freq_base, is_swa, n_tok};
    rad_mtl_dispatch(s, "mtl_dflash2_rope_norm_ctx_multi", (uint32_t)n_head_kv, (uint32_t)n_tok, 1, 32, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

int rad_dspark_rope_norm_qk(hipStream_t s, float* q, float* k, const float* q_norm_w, const float* k_norm_w, const int* d_pos0, int k_len, int n_head, int n_head_kv, int dh, float freq_base) {
    const void* bufs[5] = {q, k, q_norm_w, k_norm_w, d_pos0};
    Df2RopeQkParams p{1, k_len, n_head, n_head_kv, dh, freq_base, 0};
    rad_mtl_dispatch(s, "mtl_dspark_rope_norm_qk", (uint32_t)(n_head + n_head_kv), (uint32_t)k_len, 1, 32, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_dspark_rope_norm_qk_multi(hipStream_t s, float* q, float* k, const float* q_norm_w, const float* k_norm_w, const int* d_pos0, int n_users, int k_len, int n_head, int n_head_kv, int dh, float freq_base) {
    const void* bufs[5] = {q, k, q_norm_w, k_norm_w, d_pos0};
    Df2RopeQkParams p{n_users, k_len, n_head, n_head_kv, dh, freq_base, 1};
    rad_mtl_dispatch(s, "mtl_dspark_rope_norm_qk", (uint32_t)(n_head + n_head_kv), (uint32_t)(n_users * k_len), 1, 32, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_dspark_attn(hipStream_t s, const float* q, const float* k_blk, const float* v_blk, const uint16_t* kc, const uint16_t* vc, const int* d_ctx_len, float* out, int k_len, int n_head, int n_head_kv, int dh, int swa_window, int is_swa, int max_ctx) {
    if (dh == 128 && k_len >= 2 && k_len <= 8 && n_head == 4 * n_head_kv) {
        int n_splits = 8;
        ensure_df_splitk(k_len, n_head, n_splits);
        DsparkAttnSplitKParams sp{k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, 0, n_splits};
        const void* s1[9] = {q, k_blk, v_blk, kc, vc, d_ctx_len, g_df_sk_m, g_df_sk_l, g_df_sk_o};
        if (rad_mtl_has_nax()) {
            rad_mtl_dispatch(s, "mtl_nax_dspark_attn_gqa_splitk", (uint32_t)n_head_kv, 1, (uint32_t)n_splits, 128, 1, 1, s1, 9, &sp, sizeof(sp));
        } else {
            rad_mtl_dispatch(s, "mtl_dspark_attn_gqa_splitk", (uint32_t)n_head_kv, 1, (uint32_t)n_splits, 256, 1, 1, s1, 9, &sp, sizeof(sp));
        }
        const void* s2[4] = {g_df_sk_m, g_df_sk_l, g_df_sk_o, out};
        rad_mtl_dispatch(s, "mtl_dspark_attn_splitk_reduce", (uint32_t)n_head, (uint32_t)k_len, 1, 32, 1, 1, s2, 4, &sp, sizeof(sp));
        return 0;
    }
    const void* bufs[8] = {q, k_blk, v_blk, kc, vc, nullptr, d_ctx_len, out};
    DsparkAttnParams p{1, k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, 0, 0};
    rad_mtl_dispatch(s, "mtl_dspark_attn", (uint32_t)n_head, (uint32_t)k_len, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

int rad_dspark_attn_q8(hipStream_t s, const float* q, const float* k_blk, const float* v_blk, const uint16_t* kc, const uint16_t* vc, const int* d_ctx_len, void* out_q8, int k_len, int n_head, int n_head_kv, int dh, int swa_window, int is_swa, int max_ctx) {
    if (dh == 128 && k_len >= 2 && k_len <= 8 && n_head == 4 * n_head_kv) {
        int n_splits = 8;
        ensure_df_splitk(k_len, n_head, n_splits);
        void* dst_buf = out_q8;
        int eff_q8 = 1;
        if (rad_mtl_has_nax()) {
            dst_buf = rad_mtl_alloc_xf16_slot(out_q8, (size_t)(k_len + 64) * (size_t)(n_head * dh) * 2u);
            eff_q8 = 2;
        } else {
            rad_mtl_invalidate_xf16(out_q8);
        }
        DsparkAttnSplitKParams sp{k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, eff_q8, n_splits};
        const void* s1[9] = {q, k_blk, v_blk, kc, vc, d_ctx_len, g_df_sk_m, g_df_sk_l, g_df_sk_o};
        if (rad_mtl_has_nax()) {
            rad_mtl_dispatch(s, "mtl_nax_dspark_attn_gqa_splitk", (uint32_t)n_head_kv, 1, (uint32_t)n_splits, 128, 1, 1, s1, 9, &sp, sizeof(sp));
        } else {
            rad_mtl_dispatch(s, "mtl_dspark_attn_gqa_splitk", (uint32_t)n_head_kv, 1, (uint32_t)n_splits, 256, 1, 1, s1, 9, &sp, sizeof(sp));
        }
        const void* s2[4] = {g_df_sk_m, g_df_sk_l, g_df_sk_o, dst_buf};
        rad_mtl_dispatch(s, "mtl_dspark_attn_splitk_reduce", (uint32_t)n_head, (uint32_t)k_len, 1, 32, 1, 1, s2, 4, &sp, sizeof(sp));
        return 0;
    }
    rad_mtl_invalidate_xf16(out_q8);
    const void* bufs[8] = {q, k_blk, v_blk, kc, vc, nullptr, d_ctx_len, out_q8};
    DsparkAttnParams p{1, k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, 1, 0};
    rad_mtl_dispatch(s, "mtl_dspark_attn", (uint32_t)n_head, (uint32_t)k_len, 1, 256, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

int rad_dspark_attn_wmma_q8(hipStream_t s, const float* q, const float* k_blk, const float* v_blk, const uint16_t* kc, const uint16_t* vc, const int* d_ctx_len, void* out_q8, int k_len, int n_head, int n_head_kv, int dh, int swa_window, int is_swa, int max_ctx) {
    return rad_dspark_attn_q8(s, q, k_blk, v_blk, kc, vc, d_ctx_len, out_q8, k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx);
}

int rad_dspark_attn_multi(hipStream_t s, const float* q, const float* k_blk, const float* v_blk, const uint16_t* kc_pool, const uint16_t* vc_pool, const int* d_seq_ids, const int* d_ctx_lens, float* out, int n_users, int k_len, int n_head, int n_head_kv, int dh, int swa_window, int is_swa, int max_ctx) {
    if (dh == 128 && k_len >= 1 && k_len <= 8 && n_head == 4 * n_head_kv) {
        const void* bufs[8] = {q, k_blk, v_blk, kc_pool, vc_pool, d_seq_ids, d_ctx_lens, out};
        DsparkAttnParams p{n_users, k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, 0, 1};
        rad_mtl_dispatch(s, "mtl_dspark_attn_multi_gqa", (uint32_t)n_head_kv, (uint32_t)n_users, (uint32_t)cdiv(k_len, 4), 128, 1, 1, bufs, 8, &p, sizeof(p));
        return 0;
    }
    const void* bufs[8] = {q, k_blk, v_blk, kc_pool, vc_pool, d_seq_ids, d_ctx_lens, out};
    DsparkAttnParams p{n_users, k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, 0, 1};
    rad_mtl_dispatch(s, "mtl_dspark_attn", (uint32_t)n_head, (uint32_t)(n_users * k_len), 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

int rad_dspark_attn_multi_q8(hipStream_t s, const float* q, const float* k_blk, const float* v_blk, const uint16_t* kc_pool, const uint16_t* vc_pool, const int* d_seq_ids, const int* d_ctx_lens, void* out_q8, int n_users, int k_len, int n_head, int n_head_kv, int dh, int swa_window, int is_swa, int max_ctx) {
    int tot_b = n_users * k_len;
    if (dh == 128 && k_len >= 1 && k_len <= 8 && n_head == 4 * n_head_kv) {
        void* dst_buf = out_q8;
        int eff_q8 = 1;
        if (rad_mtl_has_nax()) {
            dst_buf = rad_mtl_alloc_xf16_slot(out_q8, (size_t)(tot_b + 64) * (size_t)(n_head * dh) * 2u);
            eff_q8 = 2;
        } else {
            rad_mtl_invalidate_xf16(out_q8);
        }
        const void* bufs[8] = {q, k_blk, v_blk, kc_pool, vc_pool, d_seq_ids, d_ctx_lens, dst_buf};
        DsparkAttnParams p{n_users, k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, eff_q8, 1};
        rad_mtl_dispatch(s, "mtl_dspark_attn_multi_gqa", (uint32_t)n_head_kv, (uint32_t)n_users, (uint32_t)cdiv(k_len, 4), 128, 1, 1, bufs, 8, &p, sizeof(p));
        return 0;
    }
    rad_mtl_invalidate_xf16(out_q8);
    const void* bufs[8] = {q, k_blk, v_blk, kc_pool, vc_pool, d_seq_ids, d_ctx_lens, out_q8};
    DsparkAttnParams p{n_users, k_len, n_head, n_head_kv, dh, swa_window, is_swa, max_ctx, 1, 1};
    rad_mtl_dispatch(s, "mtl_dspark_attn", (uint32_t)n_head, (uint32_t)tot_b, 1, 128, 1, 1, bufs, 8, &p, sizeof(p));
    return 0;
}

int rad_dspark_swiglu(hipStream_t s, const float* gate, const float* up, float* out, int n) {
    const void* bufs[3] = {gate, up, out};
    VecNParams p{n};
    rad_mtl_dispatch(s, "mtl_dspark_swiglu", cdiv(n, 256), 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_dspark_swiglu_q8(hipStream_t s, const float* gate, const float* up, void* out_q8, int k, int b) {
    if (rad_mtl_has_nax() && b >= 2 && (k & 31) == 0 && rad_mtl_has_tp_q4()) {
        void* oh = rad_mtl_alloc_xf16_slot(out_q8, (size_t)(b + 64) * (size_t)k * 2u);
        const void* fbufs[3] = {gate, up, oh};
        QuantQ8Params p{k, b};
        rad_mtl_dispatch(s, "mtl_nax_dspark_swiglu_f16", cdiv(b * k, 256), 1, 1, 256, 1, 1, fbufs, 3, &p, sizeof(p));
        return 0;
    }
    rad_mtl_invalidate_xf16(out_q8);
    const void* bufs[3] = {gate, up, out_q8};
    QuantQ8Params p{k, b};
    rad_mtl_dispatch(s, "mtl_dspark_swiglu_q8", cdiv(k >> 5, 4), (uint32_t)b, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_dflash2_conv(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, float* out, int n_embd, int block_size, int group_size, int side, int n_tokens) {
    const void* bufs[4] = {hidden, dynamic, base_kernel, out};
    Df2ConvParams p{n_embd, block_size, group_size, side, n_tokens, 0};
    rad_mtl_dispatch(s, "mtl_dflash2_conv", cdiv(n_embd, 256), (uint32_t)n_tokens, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dflash2_conv_add(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, float* x_inout, int n_embd, int block_size, int group_size, int side, int n_tokens) {
    const void* bufs[4] = {hidden, dynamic, base_kernel, x_inout};
    Df2ConvParams p{n_embd, block_size, group_size, side, n_tokens, 1};
    rad_mtl_dispatch(s, "mtl_dflash2_conv", cdiv(n_embd, 256), (uint32_t)n_tokens, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dflash2_conv_q8(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, void* out_q8, int n_embd, int block_size, int group_size, int side, int n_tokens) {
    if (rad_mtl_has_nax() && n_tokens >= 2 && (n_embd & 31) == 0) {
        void* xh = rad_mtl_alloc_xf16_slot(out_q8, (size_t)(n_tokens + 64) * (size_t)n_embd * 2u);
        struct Df2ConvF16Params { int n_embd; int block_size; int group_size; int side; int n_tokens; };
        Df2ConvF16Params fp{n_embd, block_size, group_size, side, n_tokens};
        const void* fbufs[4] = {hidden, dynamic, base_kernel, xh};
        rad_mtl_dispatch(s, "mtl_nax_dflash2_conv_f16", cdiv(n_embd, 256), (uint32_t)n_tokens, 1, 256, 1, 1, fbufs, 4, &fp, sizeof(fp));
        return 0;
    }
    rad_mtl_invalidate_xf16(out_q8);
    const void* bufs[4] = {hidden, dynamic, base_kernel, out_q8};
    Df2ConvParams p{n_embd, block_size, group_size, side, n_tokens, 0};
    rad_mtl_dispatch(s, "mtl_dflash2_conv_q8", cdiv(n_embd >> 5, 4), (uint32_t)n_tokens, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

struct Df2ConvPackedParamsHost {
    int n_embd;
    int group_size;
    int side;
    int b_cnt;
    int add_mode;
};

int rad_dflash2_conv_packed(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* out, int n_embd, int group_size, int side, int b) {
    const void* bufs[5] = {hidden, dynamic, base_kernel, d_is_anchor, out};
    Df2ConvPackedParamsHost p{n_embd, group_size, side, b, 0};
    rad_mtl_dispatch(s, "mtl_dflash2_conv_packed", cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_dflash2_conv_packed_q8(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, void* out_q8, int n_embd, int group_size, int side, int b) {
    if ((n_embd & 31) != 0 || b <= 0) return 1;
    rad_mtl_invalidate_xf16(out_q8);
    const void* bufs[5] = {hidden, dynamic, base_kernel, d_is_anchor, out_q8};
    Df2ConvPackedParamsHost p{n_embd, group_size, side, b, 0};
    rad_mtl_dispatch(s, "mtl_dflash2_conv_packed_q8", cdiv(n_embd >> 5, 4), (uint32_t)b, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_dflash2_conv_add_packed(hipStream_t s, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* x_inout, int n_embd, int group_size, int side, int b) {
    const void* bufs[5] = {hidden, dynamic, base_kernel, d_is_anchor, x_inout};
    Df2ConvPackedParamsHost p{n_embd, group_size, side, b, 1};
    rad_mtl_dispatch(s, "mtl_dflash2_conv_packed", cdiv(n_embd, 256), (uint32_t)b, 1, 256, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_dflash2_gather_pred_f32(hipStream_t s, const float* src, float* dst, const int* d_idx, int n_embd, int n_pred) {
    if ((n_embd & 3) != 0 || n_pred <= 0) return 1;
    struct Df2GatherPredParamsHost { int n_embd; int n_pred; };
    Df2GatherPredParamsHost p{n_embd, n_pred};
    const void* bufs[3] = {src, dst, d_idx};
    rad_mtl_dispatch(s, "mtl_dflash2_gather_pred_f32", cdiv(n_embd >> 2, 256), (uint32_t)n_pred, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_dflash2_select_path_packed(hipStream_t s, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, const int* d_u_off, const int* d_u_len, const int* d_p_off, int* d_draft_toks, int n_users, int rank, float softcap) {
    struct Df2SelectPackedParamsHost { int n_users; int rank; float softcap; };
    Df2SelectPackedParamsHost p{n_users, rank, softcap};
    const void* bufs[9] = {cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_u_off, d_u_len, d_p_off, d_draft_toks};
    rad_mtl_dispatch(s, "mtl_dflash2_select_path_packed", (uint32_t)n_users, 1, 1, 256, 1, 1, bufs, 9, &p, sizeof(p));
    return 0;
}

int rad_dflash2_rmsnorm_q8(hipStream_t s, const float* x, const float* w, float* y_f32, void* y_q8, int n_embd, int n_tokens, float eps) {
    const void* bufs[4] = {x, w, y_f32, y_q8};
    RmsNormParams p{n_embd, n_tokens, y_f32 != nullptr ? 1 : 0, eps};
    rad_mtl_dispatch(s, "mtl_dflash2_rmsnorm_q8", (uint32_t)n_tokens, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    rad_mtl_set_xf16_from_f32(s, y_f32, y_q8, n_embd, n_tokens);
    return 0;
}

int rad_dflash2_rmsnorm_q8_pred_multi(hipStream_t s, const float* x, const float* w, float* y_f32, void* y_q8, int n_embd, int n_users, int k_len, float eps) {
    int n_pred = n_users * (k_len - 1);
    struct RmsNormPredMultiParams { int n; int n_users; int k_len; int out_mode; float eps; };
    void* dst_buf = y_q8;
    int out_mode = 1;
    if (rad_mtl_has_nax() && n_pred >= 2 && (n_embd & 31) == 0 && rad_mtl_has_tp_q4()) {
        dst_buf = rad_mtl_alloc_xf16_slot(y_q8, (size_t)(n_pred + 64) * (size_t)n_embd * 2u);
        out_mode = 2;
    } else {
        rad_mtl_invalidate_xf16(y_q8);
    }
    const void* bufs[4] = {x, w, y_f32, dst_buf};
    RmsNormPredMultiParams p{n_embd, n_users, k_len, out_mode, eps};
    rad_mtl_dispatch(s, "mtl_dflash2_rmsnorm_q8_pred_multi", (uint32_t)n_pred, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dflash2_qkv_q4(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k_out, float* v_out, int k_dim, int q_dim, int kv_dim, int b) {
    Df2QkvParams p{k_dim, q_dim, kv_dim, b};
    if (rad_mtl_is_tp_q4(wq) || rad_mtl_is_tp_q4(wk) || rad_mtl_is_tp_q4(wv)) {
        if (rad_mtl_has_nax() && b >= 2 && (k_dim & 31) == 0 && (q_dim & 31) == 0 && (kv_dim & 31) == 0
            && rad_mtl_is_tp_q4(wq) && rad_mtl_is_tp_q4(wk) && rad_mtl_is_tp_q4(wv)) {
            void* xh = rad_mtl_find_xf16_slot(xq);
            if (xh != nullptr) {
                const void* fbufs[7] = {wq, wk, wv, xh, q, k_out, v_out};
                rad_mtl_dispatch(s, "mtl_nax_dflash2_qkv_q4_tp_f16", cdiv(q_dim + 2 * kv_dim, 32), cdiv(b, 16), 1, 64, 1, 1, fbufs, 7, &p, sizeof(p));
                return 0;
            }
        }
        return 1;
    }
    const void* bufs[7] = {wq, wk, wv, xq, q, k_out, v_out};
    if (b >= 3 && rad_mtl_has_nax() && (k_dim & 31) == 0 && (q_dim & 31) == 0 && (kv_dim & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_dflash2_qkv_q4", cdiv(q_dim + 2 * kv_dim, 32), cdiv(b, 16), 1, 64, 1, 1, bufs, 7, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_dflash2_qkv_q4", cdiv(q_dim + 2 * kv_dim, 32), cdiv(b, 8), 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

int rad_dflash2_kv_q4(hipStream_t s, const uint8_t* wk, const uint8_t* wv, const void* xq, float* k_out, float* v_out, int kv_dim, int k_dim, int b) {
    rad_gemm_q4_0_sudot4(s, wk, xq, k_out, kv_dim, k_dim, b);
    rad_gemm_q4_0_sudot4(s, wv, xq, v_out, kv_dim, k_dim, b);
    return 0;
}

int rad_dflash2_gu_swiglu_q8(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const void* xq, void* out_q8, int n_ff, int k_dim, int b) {
    Df2GuParams p{n_ff, k_dim, b};
    if (rad_mtl_is_tp_q4(wg) || rad_mtl_is_tp_q4(wu)) {
        if (rad_mtl_has_nax() && b >= 2 && (k_dim & 31) == 0 && (n_ff & 31) == 0
            && rad_mtl_is_tp_q4(wg) && rad_mtl_is_tp_q4(wu)) {
            void* xh = rad_mtl_find_xf16_slot(xq);
            if (xh != nullptr) {
                void* oh = rad_mtl_alloc_xf16_slot(out_q8, (size_t)(b + 64) * (size_t)n_ff * 2u);
                const void* fbufs[4] = {wg, wu, xh, oh};
                rad_mtl_dispatch(s, "mtl_nax_dflash2_gu_swiglu_q4_tp_f16", cdiv(n_ff, 32), cdiv(b, 16), 1, 128, 1, 1, fbufs, 4, &p, sizeof(p));
                return 0;
            }
        }
        return 1;
    }
    rad_mtl_invalidate_xf16(out_q8);
    const void* bufs[4] = {wg, wu, xq, out_q8};
    if (b >= 3 && rad_mtl_has_nax() && (k_dim & 31) == 0 && (n_ff & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_dflash2_gu_swiglu_q8", cdiv(n_ff, 32), cdiv(b, 16), 1, 64, 1, 1, bufs, 4, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_dflash2_gu_swiglu_q8", cdiv(n_ff, 32), cdiv(b, 8), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dflash2_proj_conv_add_q4(hipStream_t s, const uint8_t* w, const void* xq, const float* dynamic, const float* base_kernel, float* x_inout, int n_embd, int k_dim, int group_size, int side, int b) {
    int bs = (side >> 8) ? (side >> 8) : 8;
    int s_clean = side & 1;
    Df2ProjConvAddParams p{n_embd, k_dim, group_size, s_clean, b, bs};
    if (rad_mtl_is_tp_q4(w)) {
        if (rad_mtl_has_nax() && b >= 2 && (k_dim & 31) == 0 && (n_embd & 31) == 0) {
            void* xh = rad_mtl_find_xf16_slot(xq);
            if (xh != nullptr) {
                const void* fbufs[5] = {w, xh, dynamic, base_kernel, x_inout};
                rad_mtl_dispatch(s, "mtl_nax_dflash2_proj_conv_add_q4_tp_f16", cdiv(n_embd, 32), cdiv(b, 16), 1, 128, 1, 1, fbufs, 5, &p, sizeof(p));
                return 0;
            }
        }
        return 1;
    }
    const void* bufs[5] = {w, xq, dynamic, base_kernel, x_inout};
    if (b >= 3 && rad_mtl_has_nax() && (k_dim & 31) == 0 && (n_embd & 31) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_dflash2_proj_conv_add_q4", cdiv(n_embd, 32), cdiv(b, 8), 1, 64, 1, 1, bufs, 5, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_dflash2_proj_conv_add_q4", cdiv(n_embd, 32), cdiv(b, 8), 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

int rad_dflash2_qkv_bf16(hipStream_t s, const uint16_t* wq, const uint16_t* wk, const uint16_t* wv, const void* xq, float* q, float* k_out, float* v_out, int k_dim, int q_dim, int kv_dim, int b) {
    Df2QkvParams p{k_dim, q_dim, kv_dim, b};
    void* xh = rad_mtl_find_xf16_slot(xq);
    void* wqh = rad_mtl_cached_bf16_w_f16(wq, (size_t)q_dim * (size_t)k_dim);
    void* wkh = rad_mtl_cached_bf16_w_f16(wk, (size_t)kv_dim * (size_t)k_dim);
    void* wvh = rad_mtl_cached_bf16_w_f16(wv, (size_t)kv_dim * (size_t)k_dim);
    const void* fbufs[7] = {wqh, wkh, wvh, xh, q, k_out, v_out};
    rad_mtl_dispatch(s, "mtl_nax_dflash2_qkv_f16", cdiv(q_dim + 2 * kv_dim, 32), cdiv(b, 16), 1, 64, 1, 1, fbufs, 7, &p, sizeof(p));
    return 0;
}

int rad_dflash2_gu_swiglu_bf16(hipStream_t s, const uint16_t* wg, const uint16_t* wu, const void* xq, void* out_tag, int n_ff, int k_dim, int b) {
    Df2GuParams p{n_ff, k_dim, b};
    void* xh = rad_mtl_find_xf16_slot(xq);
    void* wgh = rad_mtl_cached_bf16_w_f16(wg, (size_t)n_ff * (size_t)k_dim);
    void* wuh = rad_mtl_cached_bf16_w_f16(wu, (size_t)n_ff * (size_t)k_dim);
    void* oh = rad_mtl_alloc_xf16_slot(out_tag, (size_t)(b + 64) * (size_t)n_ff * 2u);
    const void* fbufs[4] = {wgh, wuh, xh, oh};
    rad_mtl_dispatch(s, "mtl_nax_dflash2_gu_swiglu_f16", cdiv(n_ff, 32), cdiv(b, 16), 1, 128, 1, 1, fbufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dflash2_proj_conv_add_bf16(hipStream_t s, const uint16_t* w, const void* xq, const float* dynamic, const float* base_kernel, float* x_inout, int n_embd, int k_dim, int group_size, int side, int b) {
    int bs = (side >> 8) ? (side >> 8) : 8;
    int s_clean = side & 1;
    Df2ProjConvAddParams p{n_embd, k_dim, group_size, s_clean, b, bs};
    void* xh = rad_mtl_find_xf16_slot(xq);
    void* wh = rad_mtl_cached_bf16_w_f16(w, (size_t)n_embd * (size_t)k_dim);
    const void* fbufs[5] = {wh, xh, dynamic, base_kernel, x_inout};
    rad_mtl_dispatch(s, "mtl_nax_dflash2_proj_conv_add_f16", cdiv(n_embd, 32), cdiv(b, 16), 1, 128, 1, 1, fbufs, 5, &p, sizeof(p));
    return 0;
}

static void* g_topk_shard_ids = nullptr;
static void* g_topk_shard_vals = nullptr;
static size_t g_topk_shard_cap = 0;

int rad_dflash2_topk16(hipStream_t s, const float* logits, int* cand_ids, float* cand_vals, int vocab_padded, int vocab_unpadded, int n_rows) {
    constexpr int kShards = 16;
    if (n_rows > 0 && n_rows <= 256 && vocab_unpadded >= 4096) {
        size_t need = (size_t)n_rows * (size_t)kShards * 16u * 4u;
        size_t floor_b = 256u * (size_t)kShards * 16u * 4u;
        if (need < floor_b) need = floor_b;
        if (need > g_topk_shard_cap) {
            hipMalloc(&g_topk_shard_ids, need);
            hipMalloc(&g_topk_shard_vals, need);
            g_topk_shard_cap = need;
        }
        struct Df2TopkShardParams { int vocab_padded; int vocab_unpadded; int n_rows; int n_shards; };
        Df2TopkShardParams sp{vocab_padded, vocab_unpadded, n_rows, kShards};
        const void* b1[3] = {logits, g_topk_shard_ids, g_topk_shard_vals};
        rad_mtl_dispatch(s, "mtl_dflash2_topk16_s1", (uint32_t)kShards, (uint32_t)n_rows, 1, 128, 1, 1, b1, 3, &sp, sizeof(sp));
        const void* b2[4] = {g_topk_shard_ids, g_topk_shard_vals, cand_ids, cand_vals};
        rad_mtl_dispatch(s, "mtl_dflash2_topk16_s2", (uint32_t)n_rows, 1, 1, 256, 1, 1, b2, 4, &sp, sizeof(sp));
        return 0;
    }
    const void* bufs[3] = {logits, cand_ids, cand_vals};
    Df2TopkParams p{vocab_padded, vocab_unpadded, n_rows};
    rad_mtl_dispatch(s, "mtl_dflash2_topk16", (uint32_t)n_rows, 1, 1, 128, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_dflash2_select_path(hipStream_t s, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, int* d_draft_toks, int* d_best_b, int n_users, int k_len, int rank, float softcap, float evict_alpha) {
    const void* bufs[7] = {cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_draft_toks, d_best_b};
    Df2SelectParams p{n_users, k_len, rank, d_best_b != nullptr ? 1 : 0, softcap, evict_alpha};
    rad_mtl_dispatch(s, "mtl_dflash2_select_path", (uint32_t)n_users, 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

int rad_dflash2_select_tree(hipStream_t s, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, int* d_tree_toks, int* d_tree_parent, int* d_tree_depth, uint32_t* d_tree_anc, int* d_best_b, int k_len, int tree_b, int rank, float softcap, float evict_alpha) {
    const void* bufs[10] = {cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_tree_toks, d_tree_parent, d_tree_depth, d_tree_anc, d_best_b};
    Df2TreeParams p{k_len, tree_b, rank, d_best_b != nullptr ? 1 : 0, softcap, evict_alpha};
    rad_mtl_dispatch(s, "mtl_dflash2_select_tree", 1, 1, 1, 256, 1, 1, bufs, 10, &p, sizeof(p));
    return 0;
}

struct DsPackVerifyMetaParams { int pos0; int b; int is_tree; };

int rad_dstreamer_pack_verify_meta(hipStream_t s, const int* d_tree_pack, int* d_verify_meta, int pos0, int b, int is_tree) {
    const void* bufs[2] = {d_tree_pack, d_verify_meta};
    DsPackVerifyMetaParams p{pos0, b, is_tree};
    rad_mtl_dispatch(s, "mtl_dstreamer_pack_verify_meta", 1, 1, 1, 32, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_dspark_init_multi(hipStream_t s, const float* anchors, const float* mask_embd, float* x, int n_embd, int n_users, int k_len) {
    const void* bufs[3] = {anchors, mask_embd, x};
    DsparkInitMultiParams p{n_embd, n_users, k_len};
    rad_mtl_dispatch(s, "mtl_dspark_init_multi", cdiv(n_embd, 256), (uint32_t)(n_users * k_len), 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_dspark_scatter_toks(hipStream_t s, const int* src_toks, int* dst_toks, int n_users, int k_len, int slot) {
    const void* bufs[2] = {src_toks, dst_toks};
    DsparkScatterParams p{n_users, k_len, slot};
    rad_mtl_dispatch(s, "mtl_dspark_scatter_toks", cdiv(n_users, 64), 1, 1, 64, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_dspark_markov_inp(hipStream_t s, const float* state, const uint16_t* w1_bf16, const int* d_prev_tok, const float* hidden_i, const float* ctx_m, float* out, int n_embd, int rank, int mode) {
    const void* bufs[7] = {state, w1_bf16, d_prev_tok, hidden_i, ctx_m, nullptr, out};
    DsparkMarkovParams p{n_embd, rank, mode, 1, 1, -1};
    rad_mtl_dispatch(s, "mtl_dspark_markov_inp", cdiv(n_embd + rank, 256), 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

int rad_dspark_markov_inp_multi(hipStream_t s, const float* states, const uint16_t* w1_bf16, const int* d_draft_toks, const float* hidden, const float* ctx_m_pool, const int* d_seq_ids, float* out, int n_embd, int rank, int n_users, int k_len, int slot) {
    const void* bufs[7] = {states, w1_bf16, d_draft_toks, hidden, ctx_m_pool, d_seq_ids, out};
    DsparkMarkovParams p{n_embd, rank, 0, n_users, k_len, slot};
    rad_mtl_dispatch(s, "mtl_dspark_markov_inp", cdiv(n_embd + rank, 256), (uint32_t)n_users, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

int rad_dspark_markov_update(hipStream_t s, const float* joint, const float* bias, float* state, float* markov_out, int rank) {
    const void* bufs[4] = {joint, bias, state, markov_out};
    DsparkMarkovParams p{0, rank, 0, 1, 1, -1};
    rad_mtl_dispatch(s, "mtl_dspark_markov_update", cdiv(rank, 256), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dspark_markov_update_multi(hipStream_t s, const float* joint, const float* bias, float* states, float* markov_out, int rank, int n_users) {
    const void* bufs[4] = {joint, bias, states, markov_out};
    DsparkMarkovParams p{0, rank, 0, n_users, 1, -1};
    rad_mtl_dispatch(s, "mtl_dspark_markov_update", cdiv(rank, 256), (uint32_t)n_users, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dspark_add_bias(hipStream_t s, const float* hidden_i, const float* delta, const float* bias, float* out, int n_embd) {
    const void* bufs[4] = {hidden_i, delta, bias, out};
    DsparkMarkovParams p{n_embd, 0, 0, 1, 1, -1};
    rad_mtl_dispatch(s, "mtl_dspark_add_bias", cdiv(n_embd, 256), 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_dspark_add_bias_multi(hipStream_t s, const float* hidden, const float* delta, const float* bias, float* out, int n_embd, int n_users, int k_len, int slot) {
    const void* bufs[4] = {hidden, delta, bias, out};
    DsparkMarkovParams p{n_embd, 0, 0, n_users, k_len, slot};
    rad_mtl_dispatch(s, "mtl_dspark_add_bias", cdiv(n_embd, 256), (uint32_t)n_users, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

static void* g_vis_xh = nullptr;
static size_t g_vis_xh_cap = 0;
static const void* g_vis_xh_tag = nullptr;
static hipStream_t g_vis_xh_stream = nullptr;
static int g_vis_xh_k = 0;
static int g_vis_xh_b = 0;
static void* g_vis_xi8 = nullptr;
static size_t g_vis_xi8_cap = 0;
static void* g_vis_sx = nullptr;
static size_t g_vis_sx_cap = 0;
static const void* g_vis_xi8_tag = nullptr;
static hipStream_t g_vis_xi8_stream = nullptr;
static int g_vis_xi8_k = 0;
static int g_vis_xi8_b = 0;
static void* g_vis_qkv_h = nullptr;
static size_t g_vis_qkv_h_cap = 0;
struct VisWI8Entry { void* wi8; void* sw; };
static std::unordered_map<const void*, VisWI8Entry> g_vis_wi8_cache;
static void* grow_vis_buf(void*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr == g_vis_xh) { g_vis_xh_tag = nullptr; g_vis_xh_stream = nullptr; }
        if (ptr == g_vis_xi8 || ptr == g_vis_sx) { g_vis_xi8_tag = nullptr; g_vis_xi8_stream = nullptr; }
        if (ptr) hipFree(ptr);
        size_t alloc = need + (need >> 2) + 4096u;
        hipMalloc(&ptr, alloc);
        cap = alloc;
    }
    return ptr;
}
static inline void inv_vis_x(const void* dst) {
    if (dst == nullptr || g_vis_xh_tag == dst) { g_vis_xh_tag = nullptr; g_vis_xh_stream = nullptr; }
    if (dst == nullptr || g_vis_xi8_tag == dst) { g_vis_xi8_tag = nullptr; g_vis_xi8_stream = nullptr; }
}
extern "C" void rad_mtl_inv_vis_x(const void* dst) {
    inv_vis_x(dst);
}
extern "C" void rad_mtl_vis_evict_ptr(const void* ptr) {
    if (!ptr) return;
    inv_vis_x(ptr);
    auto it = g_vis_wi8_cache.find(ptr);
    if (it != g_vis_wi8_cache.end()) {
        VisWI8Entry ent = it->second;
        g_vis_wi8_cache.erase(it);
        if (ent.wi8) hipFree(ent.wi8);
        if (ent.sw) hipFree(ent.sw);
    }
}
extern "C" void rad_mtl_vis_cache_clear() {
    g_vis_xh_tag = nullptr;
    g_vis_xh_stream = nullptr;
    g_vis_xi8_tag = nullptr;
    g_vis_xi8_stream = nullptr;
    for (auto& kv : g_vis_wi8_cache) {
        if (kv.second.wi8) hipFree(kv.second.wi8);
        if (kv.second.sw) hipFree(kv.second.sw);
    }
    g_vis_wi8_cache.clear();
}
static VisWI8Entry get_cached_vis_wi8(hipStream_t s, const uint16_t* w, int n, int k) {
    auto it = g_vis_wi8_cache.find(w);
    if (it != g_vis_wi8_cache.end()) return it->second;
    int n_pad = (n + 127) & ~127;
    void* wi8 = nullptr;
    void* sw = nullptr;
    hipMalloc(&wi8, (size_t)n_pad * (size_t)k);
    hipMalloc(&sw, (size_t)n_pad * 4u);
    struct NaxVisGemmParams { int N; int K; int B; int has_bias; int B_pad; };
    NaxVisGemmParams np{n, k, n, 0, n_pad};
    const void* bufs[3] = {w, wi8, sw};
    rad_mtl_dispatch(s, "mtl_nax_f16_to_i8_row_vis", (uint32_t)n_pad, 1, 1, 256, 1, 1, bufs, 3, &np, sizeof(np));
    VisWI8Entry ent{wi8, sw};
    g_vis_wi8_cache[w] = ent;
    return ent;
}

int rad_gemm_f16_bias(hipStream_t s, const uint16_t* w, const float* bias, const float* x, float* y, int n, int k, int b) {
    inv_vis_x(y);
    if (rad_ane_gemm_f16_bias(s, w, bias, x, y, n, k, b)) {
        return 0;
    }
    static int use_vit_i8 = (getenv("RAD_VIT_I8") != nullptr && strcmp(getenv("RAD_VIT_I8"), "1") == 0) ? 1 : 0;
    if (use_vit_i8 && b >= 256 && rad_mtl_has_nax() && (k & 63) == 0 && (n & 127) == 0) {
        int b_pad = (b + 127) & ~127;
        void* xi8 = grow_vis_buf(g_vis_xi8, g_vis_xi8_cap, (size_t)b_pad * (size_t)k);
        void* sx = grow_vis_buf(g_vis_sx, g_vis_sx_cap, (size_t)b_pad * 4u);
        struct NaxVisGemmParams { int N; int K; int B; int has_bias; int B_pad; };
        NaxVisGemmParams np{n, k, b, bias != nullptr ? 1 : 0, b_pad};
        if (g_vis_xi8_stream != s || g_vis_xi8_tag != x || g_vis_xi8_k != k || g_vis_xi8_b != b) {
            const void* qbufs[3] = {x, xi8, sx};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_i8_pad_vis", (uint32_t)b_pad, 1, 1, 256, 1, 1, qbufs, 3, &np, sizeof(np));
            g_vis_xi8_tag = x;
            g_vis_xi8_stream = s;
            g_vis_xi8_k = k;
            g_vis_xi8_b = b;
        }
        VisWI8Entry we = get_cached_vis_wi8(s, w, n, k);
        const void* gbufs[6] = {we.wi8, bias ? bias : (const float*)sx, xi8, y, we.sw, sx};
        uint32_t gx = cdiv(n, 128);
        uint32_t gy = cdiv(b, 128);
        uint32_t tot_tiles = gx * gy;
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_bias_128x128_8sg", 16, cdiv((int)tot_tiles, 16), 1, 256, 1, 1, gbufs, 6, &np, sizeof(np));
        return 0;
    }
    if (b >= 128 && rad_mtl_has_nax() && (k & 63) == 0 && (n & 63) == 0) {
        int b_pad = (b + 127) & ~127;
        void* xh = grow_vis_buf(g_vis_xh, g_vis_xh_cap, (size_t)b_pad * (size_t)k * 2u);
        struct NaxVisGemmParams { int N; int K; int B; int has_bias; int B_pad; };
        NaxVisGemmParams np{n, k, b, bias != nullptr ? 1 : 0, b_pad};
        if (g_vis_xh_stream != s || g_vis_xh_tag != x || g_vis_xh_k != k || g_vis_xh_b != b) {
            const void* cbufs[2] = {x, xh};
            rad_mtl_dispatch(s, "mtl_nax_f32_to_f16_pad", cdiv(k >> 2, 256), (uint32_t)b_pad, 1, 256, 1, 1, cbufs, 2, &np, sizeof(np));
            g_vis_xh_tag = x;
            g_vis_xh_stream = s;
            g_vis_xh_k = k;
            g_vis_xh_b = b;
        }
        const void* gbufs[4] = {w, bias ? (const void*)bias : (const void*)w, xh, y};
        if ((n & 127) == 0 && b >= 256) {
            uint32_t gx = cdiv(n, 128);
            uint32_t gy = cdiv(b, 128);
            uint32_t tot_tiles = gx * gy;
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_bias_128x128_8sg", 16, cdiv((int)tot_tiles, 16), 1, 256, 1, 1, gbufs, 4, &np, sizeof(np));
        } else {
            uint32_t gx = cdiv(n, 64);
            uint32_t gy = cdiv(b, 128);
            uint32_t tot_tiles = gx * gy;
            rad_mtl_dispatch(s, "mtl_nax_gemm_f16_bias_128x64", 16, cdiv((int)tot_tiles, 16), 1, 128, 1, 1, gbufs, 4, &np, sizeof(np));
        }
        return 0;
    }
    const void* bufs[4] = {w, bias ? (const void*)bias : (const void*)w, x, y};
    VisGemmParams p{n, k, b, bias != nullptr ? 1 : 0};
    if (b >= 16 && rad_mtl_has_nax() && (k & 15) == 0) {
        rad_mtl_dispatch(s, "mtl_nax_gemm_f16_bias", cdiv(n, 64), cdiv(b, 32), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
        return 0;
    }
    rad_mtl_dispatch(s, "mtl_gemm_f16_bias", cdiv(n, 32), cdiv(b, 32), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_layernorm_f32(hipStream_t s, const float* x, const float* w, const float* b, float* y, int n, int rows, float eps) {
    inv_vis_x(y);
    const void* bufs[4] = {x, w, b, y};
    VisLnParams p{n, rows, b != nullptr ? 1 : 0, eps};
    rad_mtl_dispatch(s, "mtl_layernorm_f32", (uint32_t)rows, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_gelu_f32(hipStream_t s, float* x, size_t n) {
    inv_vis_x(x);
    const void* bufs[1] = {x};
    VisGeluParams p{(uint64_t)n};
    uint64_t n4 = (n + 3u) >> 2;
    rad_mtl_dispatch(s, "mtl_gelu_f32", (uint32_t)((n4 + 255u) / 256u), 1, 1, 256, 1, 1, bufs, 1, &p, sizeof(p));
    return 0;
}

int rad_ls_res_add_f32(hipStream_t s, float* x, const float* delta, const float* ls_w, int n, int rows) {
    inv_vis_x(x);
    const void* bufs[3] = {x, delta, ls_w};
    VisLsParams p{n, rows};
    rad_mtl_dispatch(s, "mtl_ls_res_add_f32", cdiv(n >> 2, 256), (uint32_t)rows, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

int rad_vit_attn_f32(hipStream_t s, const float* q, const float* k, const float* v, float* o, int seq_len, int n_head, int dh) {
    inv_vis_x(o);
    if (dh == 64 && seq_len >= 32) {
        int seq_pad = (seq_len + 63) & ~63;
        size_t one_bytes = (size_t)n_head * (size_t)seq_pad * 64u * 2u;
        uint8_t* qkv_h = (uint8_t*)grow_vis_buf(g_vis_qkv_h, g_vis_qkv_h_cap, one_bytes * 3u);
        void* qh = qkv_h;
        void* kh = qkv_h + one_bytes;
        void* vh = qkv_h + one_bytes * 2u;
        int gs = (int)llround(sqrt((double)(seq_len > 1 ? seq_len - 1 : 0)));
        struct VisRopeF16Params { int seq_len; int seq_pad; int n_head; int dh; int gs; float q_scale; };
        float q_scale = (1.0f / 8.0f) * 1.44269504f;
        VisRopeF16Params rp{seq_len, seq_pad, n_head, dh, gs, q_scale};
        const void* rbufs[6] = {q, k, v, qh, kh, vh};
        rad_mtl_dispatch(s, "mtl_vit_qkv_rope_f16", (uint32_t)n_head, cdiv(seq_pad, 4), 1, 128, 1, 1, rbufs, 6, &rp, sizeof(rp));
        const void* abufs[4] = {qh, kh, vh, o};
        if (rad_mtl_has_nax()) {
            rad_mtl_dispatch(s, "mtl_nax_vit_attn_f16_32x64", (uint32_t)n_head, cdiv(seq_len, 32), 1, 128, 1, 1, abufs, 4, &rp, sizeof(rp));
        } else {
            rad_mtl_dispatch(s, "mtl_vit_attn_simd_f16", (uint32_t)n_head, cdiv(seq_len, 32), 1, 128, 1, 1, abufs, 4, &rp, sizeof(rp));
        }
        return 0;
    }
    const void* bufs[4] = {q, k, v, o};
    VisAttnParams p{seq_len, n_head, dh};
    rad_mtl_dispatch(s, "mtl_vit_attn_f32", (uint32_t)n_head, cdiv(seq_len, 4), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
    return 0;
}

int rad_vit_merge_2x2(hipStream_t s, const float* x, float* y, int grid_h, int grid_w, int c) {
    inv_vis_x(y);
    const void* bufs[2] = {x, y};
    VisMergeParams p{grid_h, grid_w, c};
    int out_tokens = (grid_h / 2) * (grid_w / 2);
    rad_mtl_dispatch(s, "mtl_vit_merge_2x2", cdiv(c, 256), (uint32_t)out_tokens, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

}
