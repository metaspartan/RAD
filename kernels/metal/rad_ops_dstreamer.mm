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

extern "C" void rad_mtl_invalidate_xf16(const void* xq);
extern "C" int rad_mtl_is_tp_q4(const void* w);
extern "C" int hipMalloc(void** ptr, size_t size);

struct DStreamerAttnF16Params {
    int kv_len;
    int blk_len;
    int n_head;
    int n_head_kv;
    int dh;
    int max_ctx;
    int attn_window;
    int has_kv;
    int use_dpos;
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
    int has_hh;
};

struct DStreamerSwiGluParams {
    int batch;
    int mlp_rank;
    int write_f32;
    int write_q8;
};

struct DStreamerConcatParams {
    int batch;
    int dim_a;
    int dim_b;
};

struct DStreamerShortlistExtractParams {
    int vocab;
    int n_rows;
    int n_cand;
};

struct DStreamerShortlistLmHeadParams {
    int batch;
    int n_cand;
    int k_dim;
    int is_q4;
    float softcap;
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
    const void* bufs[7] = {
        q,
        k_blk,
        v_blk,
        has_kv ? (const void*)k_cache : (const void*)q,
        has_kv ? (const void*)v_cache : (const void*)q,
        out,
        q
    };
    DStreamerAttnF16Params p{kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window, has_kv, 0};
    if (dh <= 128) {
        uint32_t gy = (uint32_t)((blk_len + 3) / 4);
        rad_mtl_dispatch(s, "mtl_dstreamer_attn_f16_d128", (uint32_t)n_head, gy, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    } else if (dh == 256) {
        rad_mtl_dispatch(s, "mtl_dstreamer_attn_f16_d256", (uint32_t)n_head, (uint32_t)blk_len, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_dstreamer_attn_f16", (uint32_t)n_head, (uint32_t)blk_len, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    }
    return 0;
}

int rad_dstreamer_attn_f16_dpos(
    hipStream_t s,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out,
    const int* d_kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    int has_kv = (k_cache != nullptr && v_cache != nullptr && d_kv_len != nullptr) ? 1 : 0;
    const void* bufs[7] = {
        q,
        k_blk,
        v_blk,
        has_kv ? (const void*)k_cache : (const void*)q,
        has_kv ? (const void*)v_cache : (const void*)q,
        out,
        d_kv_len ? (const void*)d_kv_len : (const void*)q
    };
    DStreamerAttnF16Params p{0, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window, has_kv, has_kv};
    if (dh <= 128) {
        uint32_t gy = (uint32_t)((blk_len + 3) / 4);
        rad_mtl_dispatch(s, "mtl_dstreamer_attn_f16_d128", (uint32_t)n_head, gy, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    } else if (dh == 256) {
        rad_mtl_dispatch(s, "mtl_dstreamer_attn_f16_d256", (uint32_t)n_head, (uint32_t)blk_len, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    } else {
        rad_mtl_dispatch(s, "mtl_dstreamer_attn_f16", (uint32_t)n_head, (uint32_t)blk_len, 1, 128, 1, 1, bufs, 7, &p, sizeof(p));
    }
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
    DStreamerGruParams p{batch, gru_hidden, b_ih != nullptr ? 1 : 0, b_hh != nullptr ? 1 : 0, 1};
    rad_mtl_dispatch(s, "mtl_dstreamer_gru_step", blocks, 1, 1, 256, 1, 1, bufs, 6, &p, sizeof(p));
    return 0;
}

int rad_dstreamer_gru_step_split(
    hipStream_t s,
    const float* ih_slot,
    const float* ih_emb,
    const float* hh,
    const float* b_ih,
    const float* b_hh,
    const float* g_in,
    float* g_out,
    int batch,
    int gru_hidden,
    int has_hh
) {
    int total = batch * gru_hidden;
    if (total <= 0) return 0;
    uint32_t blocks = (uint32_t)((total + 255) / 256);
    const void* bufs[7] = {
        ih_slot,
        ih_emb,
        (has_hh && hh) ? (const void*)hh : (const void*)ih_slot,
        b_ih ? (const void*)b_ih : (const void*)ih_slot,
        b_hh ? (const void*)b_hh : (const void*)ih_slot,
        (has_hh && g_in) ? (const void*)g_in : (const void*)g_out,
        g_out
    };
    DStreamerGruParams p{batch, gru_hidden, b_ih != nullptr ? 1 : 0, b_hh != nullptr ? 1 : 0, (has_hh && hh && g_in) ? 1 : 0};
    rad_mtl_dispatch(s, "mtl_dstreamer_gru_step_split", blocks, 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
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
    DStreamerSwiGluParams p{batch, mlp_rank, 1, 0};
    rad_mtl_dispatch(s, "mtl_dstreamer_swiglu_split", blocks, 1, 1, 256, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_dstreamer_swiglu_q8(
    hipStream_t s,
    const float* gate_up,
    float* out_f32,
    void* out_q8,
    int batch,
    int mlp_rank
) {
    if (batch <= 0 || mlp_rank <= 0 || (mlp_rank & 31) != 0) return -1;
    int nblk = mlp_rank >> 5;
    int wf = out_f32 != nullptr ? 1 : 0;
    int wq = out_q8 != nullptr ? 1 : 0;
    if (wq != 0) {
        rad_mtl_invalidate_xf16(out_q8);
    }
    const void* bufs[3] = {
        gate_up,
        wf ? (const void*)out_f32 : (const void*)gate_up,
        wq ? (const void*)out_q8 : (const void*)gate_up
    };
    DStreamerSwiGluParams p{batch, mlp_rank, wf, wq};
    rad_mtl_dispatch(s, "mtl_dstreamer_swiglu_q8", (uint32_t)nblk, (uint32_t)batch, 1, 32, 1, 1, bufs, 3, &p, sizeof(p));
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

int rad_dstreamer_shortlist_extract(
    hipStream_t s,
    const float* logits,
    int* out_ids,
    int vocab,
    int n_rows,
    int n_cand
) {
    if (vocab <= 0 || n_rows <= 0 || n_cand <= 0) return 0;
    int nt = (n_cand + 1) / 2;
    if (nt > 256) nt = 256;
    if (nt < 1) nt = 1;
    const void* bufs[2] = {logits, out_ids};
    DStreamerShortlistExtractParams p{vocab, n_rows, n_cand};
    rad_mtl_dispatch(s, "mtl_dstreamer_shortlist_extract", (uint32_t)n_rows, 1, 1, (uint32_t)nt, 1, 1, bufs, 2, &p, sizeof(p));
    return 0;
}

int rad_dstreamer_shortlist_lm_head(
    hipStream_t s,
    const uint8_t* w_q4,
    const uint16_t* w_bf16,
    int is_q4,
    const float* x_f32,
    const void* x_q8,
    const int* cand_ids,
    int* out_top_ids,
    float* out_top_vals,
    int batch,
    int n_cand,
    int k_dim,
    float softcap
) {
    if (batch <= 0 || k_dim <= 0) return 0;
    if (is_q4 == 3) {
        const void* bufs[3] = {x_f32, out_top_ids, out_top_vals};
        DStreamerShortlistLmHeadParams p{batch, n_cand, k_dim, 3, softcap};
        rad_mtl_dispatch(s, "mtl_dstreamer_top2_logits", (uint32_t)batch, 1, 1, 256, 1, 1, bufs, 3, &p, sizeof(p));
        return 0;
    }
    if (n_cand <= 0) return 0;
    const void* wq_p = w_q4 ? (const void*)w_q4 : (const void*)w_bf16;
    const void* wb_p = w_bf16 ? (const void*)w_bf16 : (const void*)w_q4;
    const void* xf_p = x_f32 ? (const void*)x_f32 : (const void*)x_q8;
    const void* xq_p = x_q8 ? (const void*)x_q8 : (const void*)x_f32;
    int mode = is_q4;
    if (mode != 0 && w_q4 != nullptr && rad_mtl_is_tp_q4(w_q4) != 0) {
        mode = 2;
    }
    DStreamerShortlistLmHeadParams p{batch, n_cand, k_dim, mode, softcap};
    if (batch <= 16 && n_cand >= 256) {
        static void* s_part_ids = nullptr;
        static void* s_part_vals = nullptr;
        if (!s_part_ids) {
            hipMalloc(&s_part_ids, 16 * 64 * sizeof(int));
            hipMalloc(&s_part_vals, 16 * 64 * sizeof(float));
        }
        if (s_part_ids && s_part_vals) {
            const void* pbufs[6] = {wq_p, wb_p, xf_p, cand_ids, s_part_ids, s_part_vals};
            rad_mtl_dispatch(s, "mtl_dstreamer_shortlist_lm_head_part", 32, (uint32_t)batch, 1, 256, 1, 1, pbufs, 6, &p, sizeof(p));
            const void* rbufs[4] = {s_part_ids, s_part_vals, out_top_ids, out_top_vals};
            rad_mtl_dispatch(s, "mtl_dstreamer_shortlist_lm_head_reduce", (uint32_t)batch, 1, 1, 32, 1, 1, rbufs, 4, nullptr, 0);
            return 0;
        }
    }
    const void* bufs[7] = {wq_p, wb_p, xf_p, xq_p, cand_ids, out_top_ids, out_top_vals};
    rad_mtl_dispatch(s, "mtl_dstreamer_shortlist_lm_head", (uint32_t)batch, 1, 1, 256, 1, 1, bufs, 7, &p, sizeof(p));
    return 0;
}

}
