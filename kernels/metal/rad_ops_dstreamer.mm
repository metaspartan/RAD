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

struct DStreamerAttnF16Params {
    int kv_len;
    int blk_len;
    int n_head;
    int n_head_kv;
    int dh;
    int max_ctx;
    int attn_window;
    int has_kv;
};

struct DStreamerAttnTqParams {
    int kv_len;
    int blk_len;
    int n_head;
    int n_head_kv;
    int dh;
    int attn_window;
    int bits;
    int has_kv;
};

struct DStreamerGruParams {
    int batch;
    int gru_hidden;
    int has_bih;
    int has_bhh;
};

struct DStreamerSwiGluParams {
    int batch;
    int mlp_rank;
};

struct DStreamerConcatParams {
    int batch;
    int dim_a;
    int dim_b;
};

extern "C" {

int rad_dstreamer_attn_f16(
    hipStream_t s,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    int has_kv = (k_cache != nullptr && v_cache != nullptr && kv_len > 0) ? 1 : 0;
    const void* bufs[6] = {q, k_blk, v_blk, has_kv ? (const void*)k_cache : (const void*)q, has_kv ? (const void*)v_cache : (const void*)q, out};
    DStreamerAttnF16Params p{kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window, has_kv};
    rad_mtl_dispatch(s, "mtl_dstreamer_attn_f16", (uint32_t)n_head, (uint32_t)blk_len, 1, 128, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_dstreamer_attn_tq(
    hipStream_t s,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint32_t* k_tq,
    const uint32_t* v_tq,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int,
    int attn_window,
    int tq_bits
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    int has_kv = (k_tq != nullptr && v_tq != nullptr && kv_len > 0) ? 1 : 0;
    const void* bufs[6] = {q, k_blk, v_blk, has_kv ? (const void*)k_tq : (const void*)q, has_kv ? (const void*)v_tq : (const void*)q, out};
    DStreamerAttnTqParams p{kv_len, blk_len, n_head, n_head_kv, dh, attn_window, tq_bits, has_kv};
    rad_mtl_dispatch(s, "mtl_dstreamer_attn_tq", (uint32_t)n_head, (uint32_t)blk_len, 1, 128, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_dstreamer_gru_step(
    hipStream_t s,
    const float* ih,
    const float* hh,
    const float* b_ih,
    const float* b_hh,
    const float* g_in,
    float* g_out,
    int batch,
    int gru_hidden
) {
    int total = batch * gru_hidden;
    if (total <= 0) return 0;
    uint32_t blocks = (uint32_t)((total + 255) / 256);
    const void* bufs[6] = {ih, hh, b_ih ? (const void*)b_ih : (const void*)ih, b_hh ? (const void*)b_hh : (const void*)hh, g_in, g_out};
    DStreamerGruParams p{batch, gru_hidden, b_ih != nullptr ? 1 : 0, b_hh != nullptr ? 1 : 0};
    rad_mtl_dispatch(s, "mtl_dstreamer_gru_step", blocks, 1, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_dstreamer_swiglu_split(
    hipStream_t s,
    const float* gate_up,
    float* out,
    int batch,
    int mlp_rank
) {
    int total = batch * mlp_rank;
    if (total <= 0) return 0;
    uint32_t blocks = (uint32_t)((total + 255) / 256);
    const void* bufs[2] = {gate_up, out};
    DStreamerSwiGluParams p{batch, mlp_rank};
    rad_mtl_dispatch(s, "mtl_dstreamer_swiglu_split", blocks, 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_dstreamer_concat_f32(
    hipStream_t s,
    const float* a,
    const float* b,
    float* out,
    int batch,
    int dim_a,
    int dim_b
) {
    int total = batch * (dim_a + dim_b);
    if (total <= 0) return 0;
    uint32_t blocks = (uint32_t)((total + 255) / 256);
    const void* bufs[3] = {a, b, out};
    DStreamerConcatParams p{batch, dim_a, dim_b};
    rad_mtl_dispatch(s, "mtl_dstreamer_concat_f32", blocks, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
    return 0;
}

}
