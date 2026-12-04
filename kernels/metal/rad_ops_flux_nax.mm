#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdlib.h>

typedef void* hipStream_t;

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);
extern "C" void rad_mtl_dispatch(
    hipStream_t s,
    const char* name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t lx, uint32_t ly, uint32_t lz,
    const void* const* bufs, int nbuf,
    const void* params, size_t psz);

static inline uint32_t cdiv_u(int a, int b) {
    return (uint32_t)((a + b - 1) / b);
}

static void* g_nax_xattn_buf = nullptr;
static size_t g_nax_xattn_cap = 0;
static void* g_nax_xattn_vpart = nullptr;
static size_t g_nax_xattn_vpart_cap = 0;

static void* grow_xbuf(void*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr) hipFree(ptr);
        ptr = nullptr;
        cap = 0;
        size_t alloc = (need + 65535u) & ~65535u;
        if (hipMalloc(&ptr, alloc) == 0) cap = alloc;
    }
    return ptr;
}

struct NaxCrossSage2Params {
    int q_len;
    int kv_len;
    int q_pad;
    int kv_pad;
    int n_head;
    int dh;
    int is_causal;
};

struct NaxMatSage2Params {
    int seq_len;
    int seq_pad;
    int n_head;
    int dh;
};

struct NaxVColChunkParams {
    int seq_len;
    int n_head;
    int n_chunks;
};

extern "C" int rad_mtl_has_nax(void);
extern "C" int rad_mtl_get_flux_i8(void);
extern "C" int rad_mtl_has_tp_q4(void);
extern "C" int rad_mtl_alloc_xf16_i8_slot(const void* xq, int k, int b, void** out_xi8, void** out_sx);

struct NaxRmsToI8ParamsHost {
    int n;
    int b;
    float eps;
    float offset;
};

extern "C" int rad_nax_rmsnorm_to_i8_try(
    hipStream_t s,
    const float* x,
    const float* w,
    void* q8_out,
    int n,
    int b,
    float eps,
    float offset)
{
    if (!rad_mtl_has_nax() || rad_mtl_get_flux_i8() == 0 || b < 128 || (n & 63) != 0 || !rad_mtl_has_tp_q4()) {
        return 0;
    }
    void* xi8 = nullptr;
    void* sx = nullptr;
    if (!rad_mtl_alloc_xf16_i8_slot(q8_out, n, b, &xi8, &sx)) {
        return 0;
    }
    NaxRmsToI8ParamsHost p{n, b, eps, offset};
    const void* bufs[4] = {x, w, xi8, sx};
    rad_mtl_dispatch(s, "mtl_nax_rmsnorm_to_i8", (uint32_t)b, 1, 1, 256, 1, 1, bufs, 4, &p, sizeof(p));
    return 1;
}

extern "C" int rad_nax_flux_cross_attn_sage2_dispatch(
    hipStream_t s,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int q_len,
    int kv_len,
    int n_head,
    int dh,
    int is_causal)
{
    if (!rad_mtl_has_nax() || !(dh == 128 || dh == 64) || q_len < 64 || kv_len < 64) {
        if (dh == 128 && q_len >= 64 && kv_len >= 64) {
            int q_pad = (q_len + 31) & ~31;
            int kv_pad = (kv_len + 31) & ~31;
            size_t q_bytes = (((size_t)n_head * (size_t)q_pad * 128u * 2u) + 255u) & ~255u;
            size_t kv_bytes = (((size_t)n_head * (size_t)kv_pad * 128u * 2u) + 255u) & ~255u;
            uint8_t* base = reinterpret_cast<uint8_t*>(grow_xbuf(g_nax_xattn_buf, g_nax_xattn_cap, q_bytes + kv_bytes * 2u));
            void* qh = base;
            void* kh = base + q_bytes;
            void* vh = base + q_bytes + kv_bytes;
            NaxMatSage2Params qp{q_len, q_pad, n_head, 128};
            NaxMatSage2Params kvp{kv_len, kv_pad, n_head, 128};
            const void* bq[2] = {q, qh};
            const void* bk[2] = {k, kh};
            const void* bv[2] = {v, vh};
            rad_mtl_dispatch(s, "mtl_rad_flux_mat_to_h16", 2, cdiv_u(q_pad, 16), (uint32_t)n_head, 16, 16, 1, bq, 2, &qp, sizeof(qp));
            rad_mtl_dispatch(s, "mtl_rad_flux_mat_to_h16", 2, cdiv_u(kv_pad, 16), (uint32_t)n_head, 16, 16, 1, bk, 2, &kvp, sizeof(kvp));
            rad_mtl_dispatch(s, "mtl_rad_flux_mat_to_h16", 2, cdiv_u(kv_pad, 16), (uint32_t)n_head, 16, 16, 1, bv, 2, &kvp, sizeof(kvp));
            NaxCrossSage2Params ap{q_len, kv_len, q_pad, kv_pad, n_head, 128, is_causal};
            const void* abufs[4] = {qh, kh, vh, out};
            rad_mtl_dispatch(s, "mtl_rad_flux_bidir_attn_h16_32x32", (uint32_t)n_head, cdiv_u(q_len, 64), 1, 256, 1, 1, abufs, 4, &ap, sizeof(ap));
            return 0;
        }
        struct RawAttnP { int q_len; int kv_len; int n_head; int dh; int is_causal; };
        const void* bufs[4] = {q, k, v, out};
        RawAttnP p{q_len, kv_len, n_head, dh, is_causal};
        rad_mtl_dispatch(s, "mtl_rad_flux_bidir_attn", (uint32_t)n_head, cdiv_u(q_len, 16), 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
        return 0;
    }
    int q_pad = (q_len + 127) & ~127;
    int kv_pad = (kv_len + 127) & ~127;
    size_t qi8_bytes = (((size_t)n_head * (size_t)q_pad * 128u) + 255u) & ~255u;
    size_t kvi8_bytes = (((size_t)n_head * (size_t)kv_pad * 128u) + 255u) & ~255u;
    size_t sq_bytes = (((size_t)n_head * (size_t)q_pad * 4u) + 255u) & ~255u;
    size_t sk_bytes = (((size_t)n_head * (size_t)kv_pad * 4u) + 255u) & ~255u;
    size_t sv_bytes = (((size_t)n_head * 128u * 4u) + 255u) & ~255u;
    uint8_t* base = reinterpret_cast<uint8_t*>(
        grow_xbuf(g_nax_xattn_buf, g_nax_xattn_cap, qi8_bytes + kvi8_bytes * 2u + sq_bytes + sk_bytes + sv_bytes * 2u));
    void* qi8 = base;
    void* ki8 = base + qi8_bytes;
    void* vi8 = base + qi8_bytes + kvi8_bytes;
    void* sq = base + qi8_bytes + kvi8_bytes * 2u;
    void* sk = base + qi8_bytes + kvi8_bytes * 2u + sq_bytes;
    void* sv = base + qi8_bytes + kvi8_bytes * 2u + sq_bytes + sk_bytes;
    void* inv_sv = base + qi8_bytes + kvi8_bytes * 2u + sq_bytes + sk_bytes + sv_bytes;

    NaxMatSage2Params qp{q_len, q_pad, n_head, dh};
    NaxMatSage2Params kvp{kv_len, kv_pad, n_head, dh};
    if (dh == 128 && kv_len >= 1024) {
        int chunks = 8;
        void* part = grow_xbuf(g_nax_xattn_vpart, g_nax_xattn_vpart_cap, (size_t)n_head * (size_t)chunks * 128u * 4u);
        NaxVColChunkParams vcp{kv_len, n_head, chunks};
        const void* p1bufs[2] = {v, part};
        rad_mtl_dispatch(s, "mtl_rad_flux_v_col_scale_p1", (uint32_t)n_head, (uint32_t)chunks, 1, 256, 1, 1, p1bufs, 2, &vcp, sizeof(vcp));
        const void* p2bufs[3] = {part, sv, inv_sv};
        rad_mtl_dispatch(s, "mtl_rad_flux_v_col_scale_p2", (uint32_t)n_head, 1, 1, 32, 1, 1, p2bufs, 3, &vcp, sizeof(vcp));
    } else {
        const void* vbufs[3] = {v, sv, inv_sv};
        rad_mtl_dispatch(s, "mtl_rad_flux_v_col_scale", (uint32_t)n_head, 2, 1, 256, 1, 1, vbufs, 3, &kvp, sizeof(kvp));
    }

    const void* bq[3] = {q, qi8, sq};
    rad_mtl_dispatch(s, "mtl_nax_flux_mat_to_sage2", (uint32_t)q_pad, (uint32_t)n_head, 1, 32, 1, 1, bq, 3, &qp, sizeof(qp));
    const void* bk[3] = {k, ki8, sk};
    rad_mtl_dispatch(s, "mtl_nax_flux_mat_to_sage2", (uint32_t)kv_pad, (uint32_t)n_head, 1, 32, 1, 1, bk, 3, &kvp, sizeof(kvp));
    const void* bv[3] = {v, vi8, inv_sv};
    rad_mtl_dispatch(s, "mtl_rad_flux_v_to_sage2", (uint32_t)kv_pad, (uint32_t)n_head, 1, 32, 1, 1, bv, 3, &kvp, sizeof(kvp));

    NaxCrossSage2Params ap{q_len, kv_len, q_pad, kv_pad, n_head, dh, is_causal};
    const void* abufs[7] = {qi8, ki8, vi8, sq, sk, sv, out};
    rad_mtl_dispatch(s, "mtl_nax_flux_cross_attn_sage2_32x128", (uint32_t)n_head, cdiv_u(q_len, 32), 1, 128, 1, 1, abufs, 7, &ap, sizeof(ap));
    return 0;
}
