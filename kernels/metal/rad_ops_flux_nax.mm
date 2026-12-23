#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>

typedef void* hipStream_t;

extern "C" int hipMalloc(void** ptr, size_t size);
extern "C" int hipFree(void* ptr);
extern "C" int hipMemGetInfo(size_t* free_b, size_t* total_b);
extern "C" void rad_mtl_dispatch(
    hipStream_t s,
    const char* name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t lx, uint32_t ly, uint32_t lz,
    const void* const* bufs, int nbuf,
    const void* params, size_t psz);
extern "C" void rad_mtl_set_flux_f16_tag(const void* ptr);
extern "C" int rad_mtl_consume_flux_f16_tag(const void* ptr);
extern "C" int rad_mtl_flux_f16_out_disabled();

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
    if (!rad_mtl_has_nax() || rad_mtl_get_flux_i8() <= 0 || b < 128 || (n & 63) != 0 || !rad_mtl_has_tp_q4()) {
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
    static int env_sage2 = -2;
    if (env_sage2 == -2) {
        const char* e = getenv("RAD_FLUX_SAGE2");
        env_sage2 = (e == nullptr) ? 0 : ((strcmp(e, "1") == 0) ? 1 : 0);
    }
    int use_sage2 = (env_sage2 > 0 && rad_mtl_has_nax() && (q_len >= 1024 || kv_len >= 1024)) ? 1 : 0;
    if (!use_sage2 || !rad_mtl_has_nax() || !(dh == 128 || dh == 64) || q_len < 64 || kv_len < 64) {
        if (dh > 128) {
            struct RawAttnP { int q_len; int kv_len; int n_head; int dh; int is_causal; };
            const void* bufs[4] = {q, k, v, out};
            RawAttnP p{q_len, kv_len, n_head, dh, is_causal};
            rad_mtl_dispatch(s, "mtl_rad_flux_bidir_attn_scalar", (uint32_t)n_head, (uint32_t)q_len, 1, 128, 1, 1, bufs, 4, &p, sizeof(p));
            return 0;
        }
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

struct Q8DirectEntry { void* wi8; void* sw; size_t bytes; };
static std::unordered_map<const void*, Q8DirectEntry> g_q8_direct_cache;
static size_t g_q8_direct_bytes = 0;
extern "C" int rad_mtl_try_claim_expect_f16(const void* dst);
extern "C" void rad_mtl_mark_f16_out(const void* ptr);
extern "C" void rad_mtl_clear_f16_out(const void* ptr);

static void* g_q8_direct_tmp_wi8 = nullptr;
static size_t g_q8_direct_tmp_wi8_cap = 0;
static void* g_q8_direct_tmp_sw = nullptr;
static size_t g_q8_direct_tmp_sw_cap = 0;

static size_t q8_direct_cache_cap() {
    static size_t cap = 0;
    if (cap == 0) {
        size_t fb = 0, tb = 0;
        hipMemGetInfo(&fb, &tb);
        cap = (tb >= (90ULL << 30)) ? (48ULL << 30) : (tb >= (44ULL << 30) ? (16ULL << 30) : (4ULL << 30));
    }
    return cap;
}

struct Q8DirectGemmParams { int n; int k; int B; float scale; };

extern "C" int rad_mtl_has_q8_direct_i8(void) {
    return g_q8_direct_cache.empty() ? 0 : 1;
}

extern "C" void rad_mtl_clear_q8_direct_i8(void) {
    for (auto& kv : g_q8_direct_cache) {
        if (kv.second.wi8) hipFree(kv.second.wi8);
        if (kv.second.sw) hipFree(kv.second.sw);
    }
    g_q8_direct_cache.clear();
    g_q8_direct_bytes = 0;
}

extern "C" int rad_mtl_q8_direct_i8_prefill(
    hipStream_t s, const uint8_t* w, void* xi8, void* sx, float* y, int n, int k, int b)
{
    Q8DirectGemmParams p{n, k, b, 1.0f};
    void* wi8 = nullptr;
    void* sw = nullptr;
    auto it = g_q8_direct_cache.find(w);
    if (it != g_q8_direct_cache.end()) {
        wi8 = it->second.wi8;
        sw = it->second.sw;
    } else {
        size_t n_pad = (size_t)((n + 127) & ~127);
        size_t wi8_bytes = n_pad * (size_t)k;
        size_t sw_bytes = n_pad * 4u;
        bool cached = false;
        if (g_q8_direct_bytes + wi8_bytes + sw_bytes <= q8_direct_cache_cap()) {
            if (hipMalloc(&wi8, wi8_bytes) == 0 && hipMalloc(&sw, sw_bytes) == 0) {
                Q8DirectGemmParams qp{n, k, 1, 1.0f};
                const void* qwbufs[3] = {w, wi8, sw};
                rad_mtl_dispatch(s, "mtl_nax_q8_0_direct_dequant_i8", (uint32_t)n, 1, 1, 128, 1, 1, qwbufs, 3, &qp, sizeof(qp));
                g_q8_direct_cache.emplace(w, Q8DirectEntry{wi8, sw, wi8_bytes + sw_bytes});
                g_q8_direct_bytes += wi8_bytes + sw_bytes;
                cached = true;
            } else {
                if (wi8) hipFree(wi8);
                if (sw) hipFree(sw);
                wi8 = nullptr;
                sw = nullptr;
            }
        }
        if (!cached) {
            wi8 = grow_xbuf(g_q8_direct_tmp_wi8, g_q8_direct_tmp_wi8_cap, wi8_bytes);
            sw = grow_xbuf(g_q8_direct_tmp_sw, g_q8_direct_tmp_sw_cap, sw_bytes);
            Q8DirectGemmParams qp{n, k, 1, 1.0f};
            const void* qwbufs[3] = {w, wi8, sw};
            rad_mtl_dispatch(s, "mtl_nax_q8_0_direct_dequant_i8", (uint32_t)n, 1, 1, 128, 1, 1, qwbufs, 3, &qp, sizeof(qp));
        }
    }
    bool want_f16_out = (rad_mtl_try_claim_expect_f16(y) != 0);
    rad_mtl_clear_f16_out(y);
    const void* ibufs[5] = {wi8, xi8, y, sw, sx};
    if (want_f16_out && (n & 127) == 0 && n >= 512 && n <= 1024 && b >= 512 && b <= 768) {
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn_f16", cdiv_u(n, 128), cdiv_u(b, 64), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
        rad_mtl_mark_f16_out(y);
    } else if (want_f16_out && (n & 255) == 0 && n >= 512 && b >= 512) {
        uint32_t gx = (n >= 4096) ? cdiv_u(n, 256) : cdiv_u(b, 64);
        uint32_t gy = (n >= 4096) ? cdiv_u(b, 64) : cdiv_u(n, 256);
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x256_8sg_dyn_f16", gx, gy, 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
        rad_mtl_mark_f16_out(y);
    } else if (!rad_mtl_flux_f16_out_disabled() && rad_mtl_get_flux_i8() > 0 && rad_mtl_has_tp_q4() && n >= 16384 && b >= 256 && (n & 127) == 0 && (k & 127) == 0) {
        rad_mtl_set_flux_f16_tag(y);
        if (b >= 2048) rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x128_8sg_dyn_f16", 16, cdiv_u((int)(cdiv_u(n, 128) * cdiv_u(b, 128)), 16), 1, 256, 1, 1, ibufs, 5, &p, sizeof(p));
        else rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn_f16", cdiv_u(n, 128), cdiv_u(b, 64), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
    } else if ((n & 127) == 0 && b >= 256) {
        uint32_t gx = (n >= 4096) ? cdiv_u(n, 128) : cdiv_u(b, 64);
        uint32_t gy = (n >= 4096) ? cdiv_u(b, 64) : cdiv_u(n, 128);
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_64x128_4sg_dyn", gx, gy, 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
    } else {
        uint32_t gx = cdiv_u(n, 64);
        uint32_t gy = cdiv_u(b, 128);
        rad_mtl_dispatch(s, "mtl_nax_gemm_i8_128x64", 16, cdiv_u((int)(gx * gy), 16), 1, 128, 1, 1, ibufs, 5, &p, sizeof(p));
    }
    return 0;
}

static void* g_pqkv_buf = nullptr;
static size_t g_pqkv_cap = 0;
static void* g_pqkv_vpart = nullptr;
static size_t g_pqkv_vpart_cap = 0;
static const void* g_pqkv_tag = nullptr;
static int g_pqkv_is_f16 = 0;
static int g_pqkv_seq = 0;
static int g_pqkv_heads = 0;

struct PackedRopeParams { int seq_len; int seq_pad; int n_head; int dh; float eps; };
struct PackedVParams { int seq_len; int seq_pad; int n_head; int dh; int n_chunks; };

extern "C" int rad_nax_flux_qkv_packed_qk_norm_rope(
    hipStream_t s, const float* qkv, const float* norm_q, const float* norm_k,
    const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps)
{
    int is_f16 = rad_mtl_consume_flux_f16_tag(qkv);
    int seq_pad = (seq_len + 127) & ~127;
    size_t i8_bytes = (((size_t)n_head * (size_t)seq_pad * 128u) + 255u) & ~255u;
    size_t sc_bytes = (((size_t)n_head * (size_t)seq_pad * 4u) + 255u) & ~255u;
    size_t sv_bytes = (((size_t)n_head * 128u * 4u) + 255u) & ~255u;
    uint8_t* base = reinterpret_cast<uint8_t*>(
        grow_xbuf(g_pqkv_buf, g_pqkv_cap, i8_bytes * 3u + sc_bytes * 2u + sv_bytes * 2u));
    void* qi8 = base;
    void* ki8 = base + i8_bytes;
    void* sq = base + i8_bytes * 3u;
    void* sk = base + i8_bytes * 3u + sc_bytes;
    const void* bufs[9] = {qkv, norm_q, norm_k, cos_tbl, sin_tbl, qi8, ki8, sq, sk};
    PackedRopeParams rp{seq_len, seq_pad, n_head, dh, eps};
    const char* kn = is_f16 ? "mtl_rad_flux_qkv_f16_qk_norm_rope_to_sage2" : "mtl_rad_flux_qkv_f32_qk_norm_rope_to_sage2";
    rad_mtl_dispatch(s, kn, (uint32_t)n_head, (uint32_t)seq_pad, 1, 32, 1, 1, bufs, 9, &rp, sizeof(rp));
    g_pqkv_tag = qkv;
    g_pqkv_is_f16 = is_f16;
    g_pqkv_seq = seq_len;
    g_pqkv_heads = n_head;
    return 0;
}

extern "C" int rad_nax_flux_qkv_packed_bidir_attn(
    hipStream_t s, const float* qkv, float* out, int seq_len, int n_head, int dh)
{
    int is_f16 = (g_pqkv_tag == qkv && g_pqkv_seq == seq_len && g_pqkv_heads == n_head) ? g_pqkv_is_f16 : 0;
    g_pqkv_tag = nullptr;
    int seq_pad = (seq_len + 127) & ~127;
    size_t i8_bytes = (((size_t)n_head * (size_t)seq_pad * 128u) + 255u) & ~255u;
    size_t sc_bytes = (((size_t)n_head * (size_t)seq_pad * 4u) + 255u) & ~255u;
    size_t sv_bytes = (((size_t)n_head * 128u * 4u) + 255u) & ~255u;
    uint8_t* base = reinterpret_cast<uint8_t*>(
        grow_xbuf(g_pqkv_buf, g_pqkv_cap, i8_bytes * 3u + sc_bytes * 2u + sv_bytes * 2u));
    void* qi8 = base;
    void* ki8 = base + i8_bytes;
    void* vi8 = base + i8_bytes * 2u;
    void* sq = base + i8_bytes * 3u;
    void* sk = base + i8_bytes * 3u + sc_bytes;
    void* sv = base + i8_bytes * 3u + sc_bytes * 2u;
    void* inv_sv = base + i8_bytes * 3u + sc_bytes * 2u + sv_bytes;

    int chunks = (seq_len >= 512) ? 8 : 1;
    void* part = grow_xbuf(g_pqkv_vpart, g_pqkv_vpart_cap, (size_t)n_head * (size_t)chunks * 128u * 4u);
    PackedVParams vp{seq_len, seq_pad, n_head, dh, chunks};
    const void* p1bufs[2] = {qkv, part};
    rad_mtl_dispatch(s, is_f16 ? "mtl_rad_flux_qkv_f16_v_col_scale_p1" : "mtl_rad_flux_qkv_f32_v_col_scale_p1",
                     (uint32_t)n_head, (uint32_t)chunks, 1, 256, 1, 1, p1bufs, 2, &vp, sizeof(vp));
    NaxVColChunkParams vcp{seq_len, n_head, chunks};
    const void* p2bufs[3] = {part, sv, inv_sv};
    rad_mtl_dispatch(s, "mtl_rad_flux_v_col_scale_p2", (uint32_t)n_head, 1, 1, 32, 1, 1, p2bufs, 3, &vcp, sizeof(vcp));
    const void* vbufs[3] = {qkv, vi8, inv_sv};
    rad_mtl_dispatch(s, is_f16 ? "mtl_rad_flux_qkv_f16_v_to_sage2" : "mtl_rad_flux_qkv_f32_v_to_sage2",
                     (uint32_t)seq_pad, (uint32_t)n_head, 1, 32, 1, 1, vbufs, 3, &vp, sizeof(vp));

    NaxMatSage2Params ap{seq_len, seq_pad, n_head, dh};
    const void* abufs[7] = {qi8, ki8, vi8, sq, sk, sv, out};
    rad_mtl_dispatch(s, "mtl_nax_flux_bidir_attn_sage2", (uint32_t)n_head, cdiv_u(seq_len, 32), 1, 128, 1, 1, abufs, 7, &ap, sizeof(ap));
    return 0;
}
