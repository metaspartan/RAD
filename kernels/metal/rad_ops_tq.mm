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

int rad_llm_gqa_decode_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    float* out, int seq_len, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int bits
) {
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
    uint32_t ny = (uint32_t)((gqa * b + 3) / 4);
    TqBatchParams p{pos0, b, n_head, n_head_kv, dh, swa_window, softcap, bits, is_tree, d_tree_anc != nullptr ? 1 : 0};
    const void* bufs[5] = {q, k_tq, v_tq, d_tree_anc ? (const void*)d_tree_anc : (const void*)q, out};
    rad_mtl_dispatch(s, "mtl_llm_gqa_batch_tq", (uint32_t)n_head_kv, ny, 1, 128, 1, 1, bufs, 5, &p, sizeof(p));
    return 0;
}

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

}
